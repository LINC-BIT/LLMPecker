from __future__ import annotations

import json
import math
import os
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF

from utils.paths import manifest_reference, resolve_manifest_reference

ImageFile.LOAD_TRUNCATED_IMAGES = True

BDD_CLASSES = [
    'pedestrian',
    'rider',
    'car',
    'truck',
    'bus',
    'train',
    'motorcycle',
    'bicycle',
    'traffic light',
    'traffic sign',
]
CLASS_TO_ID = {name: idx + 1 for idx, name in enumerate(BDD_CLASSES)}
ID_TO_CLASS = {idx + 1: name for idx, name in enumerate(BDD_CLASSES)}
NUM_CLASSES_WITH_BG = len(BDD_CLASSES) + 1

WEATHER_ALIASES = {
    'cloudy': {'overcast', 'cloudy', 'partly cloudy'},
    'rain': {'rainy', 'rain'},
    'snow': {'snowy', 'snow'},
}


def seed_all(seed: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def maybe_extract_zip(zip_path: Path, out_dir: Path) -> None:
    if not zip_path.exists() or out_dir.exists():
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(out_dir)


def _looks_like_single_label_dir(p: Path) -> bool:
    if not p.is_dir():
        return False
    sample = next(p.glob('*.json'), None)
    if sample is None:
        return False
    try:
        obj = json.loads(sample.read_text(encoding='utf-8'))
    except Exception:
        return False
    return isinstance(obj, dict) and 'frames' in obj and 'attributes' in obj


def _looks_like_aggregate_label_file(p: Path) -> bool:
    try:
        obj = json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        return False
    sample = obj[0] if isinstance(obj, list) and obj else obj
    return isinstance(sample, dict) and ('labels' in sample or 'frames' in sample) and 'image' not in sample


def find_label_sources(data_root: Path) -> Tuple[Union[Path, List[Path]], Union[Path, List[Path]]]:
    # Format A: official det_20 aggregate files, e.g. det_train.json/det_val.json.
    candidates = list(data_root.rglob('*.json'))
    train_hits = []
    val_hits = []
    for p in candidates:
        name = p.name.lower()
        rel = str(p).lower()
        parts = {part.lower() for part in p.parts}
        if 'manifests' in parts or 'results' in parts:
            continue
        if ('det' in rel or 'label' in rel) and 'train' in name:
            train_hits.append(p)
        elif ('det' in rel or 'label' in rel) and 'val' in name:
            val_hits.append(p)
    valid_train = [p for p in train_hits if _looks_like_aggregate_label_file(p)]
    valid_val = [p for p in val_hits if _looks_like_aggregate_label_file(p)]
    if valid_train and valid_val:
        valid_train.sort(key=lambda p: len(str(p)))
        valid_val.sort(key=lambda p: len(str(p)))
        return valid_train[0], valid_val[0]

    # Format B: one JSON per image, e.g. bdd100k_labels.zip with 100k/train/*.json.
    train_dirs = [p for p in data_root.rglob('train') if _looks_like_single_label_dir(p)]
    val_dirs = [p for p in data_root.rglob('val') if _looks_like_single_label_dir(p)]
    if train_dirs and val_dirs:
        train_dirs.sort(key=lambda p: len(str(p)))
        val_dirs.sort(key=lambda p: len(str(p)))
        return sorted(train_dirs[0].glob('*.json')), sorted(val_dirs[0].glob('*.json'))

    raise FileNotFoundError(
        '未找到可用的 BDD100K 检测标注。支持两种格式：'
        '1) det_train.json/det_val.json 聚合格式；'
        '2) bdd100k_labels.zip 解压后的 100k/train/*.json 与 100k/val/*.json 单文件格式。'
    )


def find_label_jsons(data_root: Path) -> Tuple[Union[Path, List[Path]], Union[Path, List[Path]]]:
    return find_label_sources(data_root)


def find_image_roots(data_root: Path) -> Dict[str, Path]:
    roots: Dict[str, Path] = {}
    for split in ['train', 'val', 'test']:
        hits = []
        for p in data_root.rglob(split):
            if not p.is_dir():
                continue
            sample = next(p.glob('*.jpg'), None)
            if sample is not None:
                hits.append(p)
        if hits:
            hits.sort(key=lambda p: len(str(p)))
            roots[split] = hits[0]
    if 'train' not in roots or 'val' not in roots:
        raise FileNotFoundError(
            f'未找到 BDD100K train/val 图片目录，请检查 {data_root} 下是否已解压 bdd100k_images_100k.zip。'
        )
    return roots


def _norm_attr(v: object) -> str:
    return str(v or '').strip().lower()


def _domain_of_record(record: Dict[str, object]) -> Optional[str]:
    attrs = record.get('attributes') or {}
    weather = _norm_attr(attrs.get('weather'))
    timeofday = _norm_attr(attrs.get('timeofday'))
    if timeofday == 'night':
        return 'night'
    for domain, aliases in WEATHER_ALIASES.items():
        if weather in aliases:
            return domain
    if timeofday == 'daytime':
        return 'daytime'
    return None


def _objects_of_record(record: Dict[str, object]) -> List[Dict[str, object]]:
    if isinstance(record.get('labels'), list):
        return record.get('labels') or []
    frames = record.get('frames') or []
    if frames and isinstance(frames[0], dict):
        return frames[0].get('objects') or []
    return []


def _record_image_name(record: Dict[str, object]) -> str:
    name = str(record.get('name') or '')
    return name if name.lower().endswith('.jpg') else f'{name}.jpg'


def _convert_labels(record: Dict[str, object]) -> Tuple[List[List[float]], List[int]]:
    boxes: List[List[float]] = []
    labels: List[int] = []
    for obj in _objects_of_record(record):
        cat = obj.get('category')
        if cat not in CLASS_TO_ID:
            continue
        box = obj.get('box2d')
        if not box:
            continue
        x1, y1, x2, y2 = float(box['x1']), float(box['y1']), float(box['x2']), float(box['y2'])
        if x2 <= x1 + 1 or y2 <= y1 + 1:
            continue
        boxes.append([x1, y1, x2, y2])
        labels.append(CLASS_TO_ID[cat])
    return boxes, labels


def _load_records(label_source: Union[Path, List[Path]]) -> List[Dict[str, object]]:
    if isinstance(label_source, list):
        records = []
        for p in label_source:
            records.append(json.loads(Path(p).read_text(encoding='utf-8')))
        return records
    obj = json.loads(Path(label_source).read_text(encoding='utf-8'))
    if isinstance(obj, list):
        return obj
    return [obj]


def build_manifest(
    label_json: Union[Path, List[Path]],
    image_root: Path,
    out_path: Path,
    domains: Sequence[str],
    max_per_domain: int = 0,
    seed: int = 1,
) -> Dict[str, int]:
    records = _load_records(label_json)
    grouped: Dict[str, List[Dict[str, object]]] = {d: [] for d in domains}
    missing_images = 0
    for idx, rec in enumerate(records):
        domain = _domain_of_record(rec)
        if domain not in grouped:
            continue
        boxes, labels = _convert_labels(rec)
        if not boxes:
            continue
        image_name = _record_image_name(rec)
        image_path = image_root / image_name
        if not image_path.exists():
            missing_images += 1
            continue
        grouped[domain].append({
            'image': manifest_reference(image_path, out_path),
            'name': image_name,
            'domain': domain,
            'boxes': boxes,
            'labels': labels,
            'image_id': idx,
            'weather': _norm_attr((rec.get('attributes') or {}).get('weather')),
            'timeofday': _norm_attr((rec.get('attributes') or {}).get('timeofday')),
        })

    rng = random.Random(seed)
    rows: List[Dict[str, object]] = []
    counts: Dict[str, int] = {}
    for domain in domains:
        items = grouped[domain]
        rng.shuffle(items)
        if max_per_domain > 0:
            items = items[:max_per_domain]
        counts[domain] = len(items)
        rows.extend(items)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    if missing_images:
        print(f'warning: skipped {missing_images} records because image files were not found under {image_root}')
    return counts


def load_manifest(manifest_path):
    rows = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    for row in rows:
        row["image"] = resolve_manifest_reference(row["image"], manifest_path)
    return rows


class BDDDetectionDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        domains: Optional[Sequence[str]] = None,
        resize_short: int = 480,
        max_size: int = 800,
        unlabeled: bool = False,
        limit: int = 0,
        shuffle_seed: Optional[int] = None,
    ):
        rows = load_manifest(manifest_path)
        if domains is not None:
            keep = set(domains)
            rows = [r for r in rows if r.get('domain') in keep]
        if shuffle_seed is not None:
            rng = random.Random(shuffle_seed)
            rng.shuffle(rows)
        if limit and limit > 0:
            rows = rows[:limit]
        if not rows:
            raise RuntimeError(f'empty BDD detection dataset: {manifest_path}, domains={domains}')
        self.rows = rows
        self.resize_short = int(resize_short)
        self.max_size = int(max_size)
        self.unlabeled = bool(unlabeled)

    def __len__(self):
        return len(self.rows)

    def _resize(self, im: Image.Image, boxes: np.ndarray) -> Tuple[Image.Image, np.ndarray]:
        w, h = im.size
        short = min(w, h)
        long = max(w, h)
        scale = self.resize_short / max(1, short)
        if long * scale > self.max_size:
            scale = self.max_size / max(1, long)
        new_w = max(16, int(round(w * scale)))
        new_h = max(16, int(round(h * scale)))
        im = TF.resize(im, [new_h, new_w])
        if boxes.size:
            boxes = boxes.copy()
            boxes[:, [0, 2]] *= new_w / w
            boxes[:, [1, 3]] *= new_h / h
        return im, boxes

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        with Image.open(row['image']) as im:
            im = im.convert('RGB')
            boxes = np.asarray(row.get('boxes', []), dtype=np.float32).reshape(-1, 4)
            im, boxes = self._resize(im, boxes)
            image = TF.to_tensor(im)

        labels = np.asarray(row.get('labels', []), dtype=np.int64)
        if self.unlabeled:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)
        target = {
            'boxes': torch.as_tensor(boxes, dtype=torch.float32),
            'labels': torch.as_tensor(labels, dtype=torch.int64),
            'image_id': torch.tensor([int(row.get('image_id', idx))], dtype=torch.int64),
            'area': torch.as_tensor((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), dtype=torch.float32) if boxes.size else torch.zeros((0,), dtype=torch.float32),
            'iscrowd': torch.zeros((len(labels),), dtype=torch.int64),
            'domain': row.get('domain', ''),
        }
        return image, target


def make_detector(num_classes: int = NUM_CLASSES_WITH_BG, arch: Optional[str] = None):
    arch = (arch or os.environ.get('DA_DET_ARCH', 'resnet50_fpn')).strip().lower()
    min_size = int(os.environ.get('DA_DET_MODEL_MIN_SIZE', os.environ.get('DA_DET_RESIZE_SHORT', '480')))
    max_size = int(os.environ.get('DA_DET_MODEL_MAX_SIZE', os.environ.get('DA_DET_MAX_SIZE', '800')))
    if arch in {'mobilenet', 'mobilenet_v3', 'mobilenet_v3_fpn', 'fasterrcnn_mobilenet_v3_large_fpn'}:
        model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None, min_size=min_size, max_size=max_size)
    elif arch in {'resnet50', 'resnet50_fpn', 'fasterrcnn_resnet50_fpn'}:
        model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=min_size, max_size=max_size)
    else:
        raise ValueError(f'unsupported DA_DET_ARCH={arch!r}; use resnet50_fpn or mobilenet_v3_fpn')
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def set_trainable_components(model: torch.nn.Module, components: Sequence[str]) -> None:
    for p in model.parameters():
        p.requires_grad = False
    comps = set(components)
    if 'roi_heads' in comps:
        for p in model.roi_heads.parameters():
            p.requires_grad = True
    if 'rpn' in comps:
        for p in model.rpn.parameters():
            p.requires_grad = True
    if 'backbone_fpn' in comps:
        for p in model.backbone.parameters():
            p.requires_grad = True


def all_trainable(model: torch.nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True


@torch.no_grad()
def make_pseudo_targets(preds: Sequence[Dict[str, torch.Tensor]], images: Sequence[torch.Tensor], threshold: float) -> Tuple[List[Dict[str, torch.Tensor]], float, float]:
    targets = []
    kept = 0
    total = 0
    scores_kept: List[float] = []
    device = images[0].device
    for img, pred in zip(images, preds):
        scores = pred.get('scores', torch.empty(0, device=device))
        total += int(scores.numel())
        keep = scores >= threshold
        boxes = pred.get('boxes', torch.empty((0, 4), device=device))[keep].detach()
        labels = pred.get('labels', torch.empty((0,), dtype=torch.long, device=device))[keep].detach()
        scores_kept.extend(scores[keep].detach().cpu().tolist())
        kept += int(labels.numel())
        h, w = img.shape[-2:]
        area = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0) if boxes.numel() else torch.zeros((0,), device=device)
        targets.append({
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.zeros((1,), dtype=torch.int64, device=device),
            'area': area,
            'iscrowd': torch.zeros((labels.numel(),), dtype=torch.int64, device=device),
        })
    ratio = kept / max(total, 1)
    mean_score = float(np.mean(scores_kept)) if scores_kept else 0.0
    return targets, float(ratio), mean_score


def box_iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-6, None)


def _ap_from_pr(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


@torch.no_grad()
def evaluate_map50(model: torch.nn.Module, loader, device: torch.device, score_thr: float = 0.05, max_batches: int = 0) -> Dict[str, float]:
    model.eval()
    gt_by_cls: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
    pred_by_cls: Dict[int, List[Tuple[int, float, np.ndarray]]] = defaultdict(list)
    image_count = 0
    for bi, (images, targets) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        images = [x.to(device) for x in images]
        outputs = model(images)
        for out, tgt in zip(outputs, targets):
            image_id = int(tgt['image_id'][0].item())
            image_count += 1
            gt_boxes = tgt['boxes'].cpu().numpy()
            gt_labels = tgt['labels'].cpu().numpy()
            for cls in range(1, NUM_CLASSES_WITH_BG):
                gt_by_cls[cls][image_id] = gt_boxes[gt_labels == cls]
            boxes = out['boxes'].detach().cpu().numpy()
            labels = out['labels'].detach().cpu().numpy()
            scores = out['scores'].detach().cpu().numpy()
            keep = scores >= score_thr
            for box, lab, score in zip(boxes[keep], labels[keep], scores[keep]):
                if 1 <= int(lab) < NUM_CLASSES_WITH_BG:
                    pred_by_cls[int(lab)].append((image_id, float(score), box.astype(np.float32)))

    aps = []
    for cls in range(1, NUM_CLASSES_WITH_BG):
        npos = sum(len(v) for v in gt_by_cls[cls].values())
        if npos == 0:
            continue
        preds = sorted(pred_by_cls[cls], key=lambda x: x[1], reverse=True)
        tp = np.zeros(len(preds), dtype=np.float32)
        fp = np.zeros(len(preds), dtype=np.float32)
        matched = {img_id: np.zeros(len(boxes), dtype=bool) for img_id, boxes in gt_by_cls[cls].items()}
        for i, (img_id, _, box) in enumerate(preds):
            gts = gt_by_cls[cls].get(img_id, np.zeros((0, 4), dtype=np.float32))
            if len(gts) == 0:
                fp[i] = 1.0
                continue
            ious = box_iou_np(box.reshape(1, 4), gts)[0]
            j = int(np.argmax(ious))
            if ious[j] >= 0.5 and not matched[img_id][j]:
                tp[i] = 1.0
                matched[img_id][j] = True
            else:
                fp[i] = 1.0
        if len(preds) == 0:
            aps.append(0.0)
            continue
        tp_c = np.cumsum(tp)
        fp_c = np.cumsum(fp)
        rec = tp_c / max(float(npos), 1.0)
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-6)
        aps.append(_ap_from_pr(rec, prec))
    return {
        'map50': float(np.mean(aps)) if aps else 0.0,
        'num_eval_images': float(image_count),
        'num_eval_classes': float(len(aps)),
    }


@torch.no_grad()
def compute_window_features(model: torch.nn.Module, loader, device: torch.device, max_batches: int = 0) -> List[float]:
    model.eval()
    img_means: List[np.ndarray] = []
    img_stds: List[np.ndarray] = []
    boxes_per_img: List[float] = []
    scores_all: List[float] = []
    class_counts = np.zeros((len(BDD_CLASSES),), dtype=np.float64)
    areas: List[float] = []
    aspects: List[float] = []
    for bi, (images, _) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        for x in images:
            arr = x.float().view(3, -1)
            img_means.append(arr.mean(dim=1).numpy())
            img_stds.append(arr.std(dim=1).numpy())
        outputs = model([x.to(device) for x in images])
        for out in outputs:
            scores = out['scores'].detach().cpu()
            keep = scores >= 0.20
            boxes = out['boxes'].detach().cpu()[keep]
            labels = out['labels'].detach().cpu()[keep]
            kept_scores = scores[keep]
            boxes_per_img.append(float(len(labels)))
            scores_all.extend(kept_scores.tolist())
            for lab in labels.tolist():
                if 1 <= int(lab) <= len(BDD_CLASSES):
                    class_counts[int(lab) - 1] += 1
            if boxes.numel():
                wh = (boxes[:, 2:] - boxes[:, :2]).clamp(min=1.0)
                areas.extend(((wh[:, 0] * wh[:, 1]) / (800.0 * 480.0)).tolist())
                aspects.extend((wh[:, 0] / wh[:, 1]).tolist())
    mean = np.mean(img_means, axis=0) if img_means else np.zeros(3)
    std = np.mean(img_stds, axis=0) if img_stds else np.zeros(3)
    probs = class_counts / max(class_counts.sum(), 1.0)
    hist_entropy = float(-(probs * np.log(probs + 1e-9)).sum() / math.log(len(BDD_CLASSES)))
    return [
        float(mean[0]), float(mean[1]), float(mean[2]),
        float(std[0]), float(std[1]), float(std[2]),
        float(np.mean(boxes_per_img)) if boxes_per_img else 0.0,
        float(np.mean(scores_all)) if scores_all else 0.0,
        float(np.std(scores_all)) if scores_all else 0.0,
        hist_entropy,
        float(np.mean(areas)) if areas else 0.0,
        float(np.std(areas)) if areas else 0.0,
        float(np.mean(aspects)) if aspects else 0.0,
        float(np.std(aspects)) if aspects else 0.0,
    ]


def optimizer_for_trainable(model: torch.nn.Module, lr: float, weight_decay: float = 1e-4):
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return None
    return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)


def move_targets_to_device(targets: Sequence[Dict[str, torch.Tensor]], device: torch.device):
    out = []
    for t in targets:
        out.append({k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()})
    return out
