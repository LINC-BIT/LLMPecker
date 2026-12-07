
from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from applications.object_detection.bdd100k import BDD_CLASSES, CLASS_TO_ID, NUM_CLASSES_WITH_BG, box_iou_np, load_manifest

ImageFile.LOAD_TRUNCATED_IMAGES = True

GLIP_ROOT_DEFAULT = 'third_party/GLIP'
GLIP_CONFIG_DEFAULT = 'third_party/GLIP/configs/pretrain/glip_Swin_T_O365_GoldG.yaml'
GLIP_WEIGHT_DEFAULT = 'checkpoints/backbones/glip_t/glip_tiny_model_o365_goldg.pth'
CAPTION = ' . '.join(BDD_CLASSES)
EPS = 1e-6


def ensure_glip_path() -> str:
    root = os.environ.get('DA_GLIP_ROOT', GLIP_ROOT_DEFAULT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def seed_all(seed: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_caption_and_spans(classes: Sequence[str] = BDD_CLASSES) -> Tuple[str, List[List[Tuple[int, int]]]]:
    caption = ''
    spans: List[List[Tuple[int, int]]] = []
    sep = ' . '
    for i, name in enumerate(classes):
        start = len(caption)
        caption += name
        end = len(caption)
        spans.append([(start, end)])
        if i != len(classes) - 1:
            caption += sep
    return caption, spans


def create_positive_map(tokenized, tokens_positive: Sequence[Sequence[Tuple[int, int]]], max_len: int = 256) -> torch.Tensor:
    positive_map = torch.zeros((len(tokens_positive), max_len), dtype=torch.float32)
    for j, tok_list in enumerate(tokens_positive):
        for beg, end in tok_list:
            beg_pos = tokenized.char_to_token(beg)
            end_pos = tokenized.char_to_token(end - 1)
            if beg_pos is None:
                for off in (1, 2, 3):
                    beg_pos = tokenized.char_to_token(beg + off)
                    if beg_pos is not None:
                        break
            if end_pos is None:
                for off in (2, 3, 4):
                    end_pos = tokenized.char_to_token(end - off)
                    if end_pos is not None:
                        break
            if beg_pos is None or end_pos is None:
                continue
            positive_map[j, beg_pos:end_pos + 1].fill_(1.0)
    return positive_map / (positive_map.sum(-1)[:, None] + EPS)


def create_label_to_token_map(positive_map: torch.Tensor, plus: int = 1) -> Dict[int, List[int]]:
    return {i + plus: torch.nonzero(positive_map[i], as_tuple=True)[0].tolist() for i in range(positive_map.shape[0])}


def _strip_module_prefix(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in state.items():
        out[k.replace('module.', '', 1) if k.startswith('module.') else k] = v
    return out


def load_glip_cfg(config_path: Optional[str] = None, device: Optional[str] = None):
    ensure_glip_path()
    from maskrcnn_benchmark.config import cfg

    cfg = cfg.clone()
    cfg.merge_from_file(config_path or os.environ.get('DA_GLIP_CONFIG', GLIP_CONFIG_DEFAULT))
    cfg.defrost()
    cfg.MODEL.DEVICE = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    cfg.MODEL.WEIGHT = os.environ.get('DA_GLIP_WEIGHT', GLIP_WEIGHT_DEFAULT)
    if os.environ.get('DA_GLIP_BERT_PATH'):
        cfg.MODEL.LANGUAGE_BACKBONE.TOKENIZER_TYPE = os.environ['DA_GLIP_BERT_PATH']
        cfg.MODEL.LANGUAGE_BACKBONE.MODEL_TYPE = 'bert-base-uncased'
    cfg.INPUT.MIN_SIZE_TRAIN = int(os.environ.get('DA_DET_RESIZE_SHORT', os.environ.get('DA_GLIP_MIN_SIZE', '800')))
    cfg.INPUT.MIN_SIZE_TEST = int(os.environ.get('DA_DET_RESIZE_SHORT', os.environ.get('DA_GLIP_MIN_SIZE', '800')))
    cfg.INPUT.MAX_SIZE_TRAIN = int(os.environ.get('DA_DET_MAX_SIZE', os.environ.get('DA_GLIP_MAX_SIZE', '1333')))
    cfg.INPUT.MAX_SIZE_TEST = int(os.environ.get('DA_DET_MAX_SIZE', os.environ.get('DA_GLIP_MAX_SIZE', '1333')))
    cfg.DATASETS.SEPARATION_TOKENS = ' . '
    cfg.DATALOADER.SIZE_DIVISIBILITY = 32
    cfg.SOLVER.USE_AMP = False
    cfg.freeze()
    return cfg


def make_glip_model(cfg=None, weight_path: Optional[str] = None, device: Optional[torch.device] = None):
    ensure_glip_path()
    from maskrcnn_benchmark.modeling.detector.generalized_vl_rcnn import GeneralizedVLRCNN

    cfg = cfg or load_glip_cfg(device=str(device) if device is not None else None)
    device = device or torch.device(cfg.MODEL.DEVICE)
    model = GeneralizedVLRCNN(cfg)
    ckpt_path = weight_path or os.environ.get('DA_GLIP_WEIGHT', GLIP_WEIGHT_DEFAULT)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt.get('model', ckpt)
    missing, unexpected = model.load_state_dict(_strip_module_prefix(state), strict=False)
    print(f'loaded GLIP-T: {ckpt_path}, missing={len(missing)}, unexpected={len(unexpected)}')
    model.to(device)
    return model


def build_glip_transform(cfg):
    mean = torch.tensor(cfg.INPUT.PIXEL_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(cfg.INPUT.PIXEL_STD, dtype=torch.float32).view(3, 1, 1)
    to_bgr255 = bool(cfg.INPUT.TO_BGR255)

    def transform(im: Image.Image, boxes: np.ndarray, train: bool = False):
        w, h = im.size
        min_size = int(cfg.INPUT.MIN_SIZE_TRAIN if train else cfg.INPUT.MIN_SIZE_TEST)
        max_size = int(cfg.INPUT.MAX_SIZE_TRAIN if train else cfg.INPUT.MAX_SIZE_TEST)
        short = min(w, h)
        long = max(w, h)
        scale = min_size / max(short, 1)
        if long * scale > max_size:
            scale = max_size / max(long, 1)
        new_w = max(16, int(round(w * scale)))
        new_h = max(16, int(round(h * scale)))
        im = TF.resize(im, [new_h, new_w])
        if boxes.size:
            boxes = boxes.copy()
            boxes[:, [0, 2]] *= new_w / w
            boxes[:, [1, 3]] *= new_h / h
        x = TF.to_tensor(im)
        x = x * 255.0 if to_bgr255 else x[[2, 1, 0]]
        x = (x - mean) / std
        return x, boxes, (new_w, new_h)

    return transform


class GLIPBDDDetectionDataset(Dataset):
    def __init__(self, manifest_path: Path, cfg, domains: Optional[Sequence[str]] = None, unlabeled: bool = False, limit: int = 0, shuffle_seed: Optional[int] = None):
        ensure_glip_path()
        from maskrcnn_benchmark.structures.bounding_box import BoxList
        self.BoxList = BoxList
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
            raise RuntimeError(f'empty GLIP BDD dataset: {manifest_path}, domains={domains}')
        self.rows = rows
        self.cfg = cfg
        self.unlabeled = bool(unlabeled)
        self.transform = build_glip_transform(cfg)
        self.caption, self.spans = build_caption_and_spans()
        self._tokenized = None
        self._class_positive_map = None

    def __len__(self):
        return len(self.rows)

    def _positive_for_labels(self, labels: torch.Tensor) -> torch.Tensor:
        if self._class_positive_map is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(self.cfg.MODEL.LANGUAGE_BACKBONE.TOKENIZER_TYPE)
            tokenized = tokenizer(self.caption, return_tensors='pt')
            self._class_positive_map = create_positive_map(tokenized, self.spans, max_len=self.cfg.MODEL.LANGUAGE_BACKBONE.MAX_QUERY_LEN)
        if labels.numel() == 0:
            return torch.zeros((0, self.cfg.MODEL.LANGUAGE_BACKBONE.MAX_QUERY_LEN), dtype=torch.float32)
        return torch.stack([self._class_positive_map[int(lb.item()) - 1] for lb in labels], dim=0)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        with Image.open(row['image']) as im:
            im = im.convert('RGB')
            boxes = np.asarray(row.get('boxes', []), dtype=np.float32).reshape(-1, 4)
            image, boxes, size = self.transform(im, boxes, train=self.unlabeled)
        labels = np.asarray(row.get('labels', []), dtype=np.int64)
        if self.unlabeled:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)
        labels_t = torch.as_tensor(labels, dtype=torch.int64)
        target = self.BoxList(torch.as_tensor(boxes, dtype=torch.float32), size, mode='xyxy')
        target.add_field('labels', labels_t)
        target.add_field('caption', self.caption)
        target.add_field('positive_map', self._positive_for_labels(labels_t))
        target.add_field('image_id', torch.tensor([int(row.get('image_id', idx))], dtype=torch.int64))
        target.add_field('domain', row.get('domain', ''))
        return image, target


def glip_collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def set_glip_trainable(model: torch.nn.Module, components: Sequence[str]) -> None:
    for p in model.parameters():
        p.requires_grad = False
    comps = set(components)
    if 'dyhead' in comps or 'rpn_head' in comps:
        for p in model.rpn.parameters():
            p.requires_grad = True
    if 'language' in comps:
        for p in model.language_backbone.parameters():
            p.requires_grad = True
    if 'swin_stage4' in comps or 'backbone_high' in comps:
        for name, p in model.backbone.named_parameters():
            if 'layers.3' in name or 'fpn' in name:
                p.requires_grad = True
    if 'swin_stage3' in comps:
        for name, p in model.backbone.named_parameters():
            if 'layers.2' in name:
                p.requires_grad = True


def set_glip_all_trainable(model: torch.nn.Module, freeze_language: bool = True) -> None:
    for p in model.parameters():
        p.requires_grad = True
    if freeze_language and hasattr(model, 'language_backbone'):
        for p in model.language_backbone.parameters():
            p.requires_grad = False


def optimizer_for_trainable(model: torch.nn.Module, lr: float, weight_decay: float = 1e-4):
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return None
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def train_loss(model, images, targets, device):
    model.train()
    images = [x.to(device) for x in images]
    targets = [t.to(device) for t in targets]
    captions = [t.get_field('caption') for t in targets]
    positive_map = torch.cat([t.get_field('positive_map') for t in targets], dim=0).to(device)
    loss_dict = model(images, targets, captions=captions, positive_map=positive_map)
    loss = sum(v for v in loss_dict.values())
    return loss, loss_dict


@torch.no_grad()
def glip_predict(model, images, cfg, device, score_thr: float = 0.05):
    model.eval()
    images = [x.to(device) for x in images]
    caption, spans = build_caption_and_spans()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.MODEL.LANGUAGE_BACKBONE.TOKENIZER_TYPE)
    tokenized = tokenizer(caption, return_tensors='pt')
    positive_map = create_positive_map(tokenized, spans, max_len=cfg.MODEL.LANGUAGE_BACKBONE.MAX_QUERY_LEN)
    plus = 1 if cfg.MODEL.RPN_ARCHITECTURE == 'VLDYHEAD' else 0
    label_to_token = create_label_to_token_map(positive_map, plus=plus)
    outputs = model(images, captions=[caption for _ in images], positive_map=label_to_token)
    preds = []
    for out in outputs:
        out = out.to(torch.device('cpu'))
        scores = out.get_field('scores') if out.has_field('scores') else torch.zeros((len(out),))
        labels = out.get_field('labels') if out.has_field('labels') else torch.zeros((len(out),), dtype=torch.long)
        keep = (scores >= score_thr) & (labels >= 1) & (labels <= len(BDD_CLASSES))
        preds.append({'boxes': out.bbox[keep].float(), 'labels': labels[keep].long(), 'scores': scores[keep].float()})
    return preds


@torch.no_grad()
def make_pseudo_boxlists(model, images, cfg, device, threshold: float):
    ensure_glip_path()
    from maskrcnn_benchmark.structures.bounding_box import BoxList
    preds = glip_predict(model, images, cfg, device, score_thr=threshold)
    targets = []
    kept = 0
    scores_all: List[float] = []
    for img, pred in zip(images, preds):
        h, w = img.shape[-2:]
        boxes = pred['boxes']
        labels = pred['labels']
        scores = pred['scores']
        kept += int(labels.numel())
        scores_all.extend(scores.tolist())
        target = BoxList(boxes, (w, h), mode='xyxy')
        target.add_field('labels', labels)
        caption, spans = build_caption_and_spans()
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg.MODEL.LANGUAGE_BACKBONE.TOKENIZER_TYPE)
        tokenized = tokenizer(caption, return_tensors='pt')
        cls_pos = create_positive_map(tokenized, spans, max_len=cfg.MODEL.LANGUAGE_BACKBONE.MAX_QUERY_LEN)
        pos = torch.stack([cls_pos[int(lb.item()) - 1] for lb in labels], dim=0) if labels.numel() else torch.zeros((0, cfg.MODEL.LANGUAGE_BACKBONE.MAX_QUERY_LEN))
        target.add_field('caption', caption)
        target.add_field('positive_map', pos)
        targets.append(target)
    return targets, float(kept / max(sum(len(p['scores']) for p in preds), 1)), float(np.mean(scores_all)) if scores_all else 0.0


@torch.no_grad()
def evaluate_map50(model, loader, cfg, device, score_thr: float = 0.05, max_batches: int = 0) -> Dict[str, float]:
    gt_by_cls: Dict[int, Dict[int, np.ndarray]] = {c: {} for c in range(1, NUM_CLASSES_WITH_BG)}
    pred_by_cls: Dict[int, List[Tuple[int, float, np.ndarray]]] = {c: [] for c in range(1, NUM_CLASSES_WITH_BG)}
    image_count = 0
    for bi, (images, targets) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        preds = glip_predict(model, images, cfg, device, score_thr=score_thr)
        for pred, tgt in zip(preds, targets):
            image_id = int(tgt.get_field('image_id')[0].item()) if tgt.has_field('image_id') else image_count
            image_count += 1
            gt_boxes = tgt.bbox.cpu().numpy()
            gt_labels = tgt.get_field('labels').cpu().numpy()
            for cls in range(1, NUM_CLASSES_WITH_BG):
                gt_by_cls[cls][image_id] = gt_boxes[gt_labels == cls]
            for box, lab, score in zip(pred['boxes'].numpy(), pred['labels'].numpy(), pred['scores'].numpy()):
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
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([0.0], prec, [0.0]))
        for i in range(len(mpre) - 1, 0, -1):
            mpre[i - 1] = max(mpre[i - 1], mpre[i])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        aps.append(float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])))
    return {'map50': float(np.mean(aps)) if aps else 0.0, 'num_eval_images': float(image_count), 'num_eval_classes': float(len(aps))}


@torch.no_grad()
def compute_window_features(model, loader, cfg, device, max_batches: int = 0) -> List[float]:
    img_means, img_stds, boxes_per_img, scores_all, areas, aspects = [], [], [], [], [], []
    class_counts = np.zeros((len(BDD_CLASSES),), dtype=np.float64)
    for bi, (images, _) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        for x in images:
            raw = x.float().view(3, -1)
            img_means.append(raw.mean(dim=1).cpu().numpy())
            img_stds.append(raw.std(dim=1).cpu().numpy())
        preds = glip_predict(model, images, cfg, device, score_thr=0.20)
        for pred in preds:
            boxes = pred['boxes']
            labels = pred['labels']
            scores = pred['scores']
            boxes_per_img.append(float(labels.numel()))
            scores_all.extend(scores.tolist())
            for lab in labels.tolist():
                if 1 <= int(lab) <= len(BDD_CLASSES):
                    class_counts[int(lab) - 1] += 1
            if boxes.numel():
                wh = (boxes[:, 2:] - boxes[:, :2]).clamp(min=1.0)
                areas.extend(((wh[:, 0] * wh[:, 1]) / max(float(images[0].shape[-1] * images[0].shape[-2]), 1.0)).tolist())
                aspects.extend((wh[:, 0] / wh[:, 1]).tolist())
    mean = np.mean(img_means, axis=0) if img_means else np.zeros(3)
    std = np.mean(img_stds, axis=0) if img_stds else np.zeros(3)
    probs = class_counts / max(class_counts.sum(), 1.0)
    hist_entropy = float(-(probs * np.log(probs + 1e-9)).sum() / math.log(len(BDD_CLASSES)))
    return [float(mean[0]), float(mean[1]), float(mean[2]), float(std[0]), float(std[1]), float(std[2]), float(np.mean(boxes_per_img)) if boxes_per_img else 0.0, float(np.mean(scores_all)) if scores_all else 0.0, float(np.std(scores_all)) if scores_all else 0.0, hist_entropy, float(np.mean(areas)) if areas else 0.0, float(np.std(areas)) if areas else 0.0, float(np.mean(aspects)) if aspects else 0.0, float(np.std(aspects)) if aspects else 0.0]
