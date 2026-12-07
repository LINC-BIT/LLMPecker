
from __future__ import annotations

import csv
import json
import os

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF

from applications.object_detection.bdd100k import BDD_CLASSES, NUM_CLASSES_WITH_BG, box_iou_np
from applications.object_detection.glip_bdd import glip_predict, load_glip_cfg, make_glip_model, seed_all

ImageFile.LOAD_TRUNCATED_IMAGES = True

WORK_ROOT = Path(os.environ.get('DA_BDD_WORK_ROOT', 'data/streams/bdd100k'))
OUT_CKPT = Path(os.environ.get('DA_STUDENT_CKPT', 'checkpoints/object_detection/glip_t_distilled_mobilenet_bdd.pt'))
OUT_DIR = Path(os.environ.get('DA_DISTILL_OUT_DIR', 'results/object_detection/distill_glip_t_to_student'))


def collate_fn(batch):
    student_images, glip_images, targets = zip(*batch)
    return list(student_images), list(glip_images), list(targets)


class DistillBDDPairDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        cfg,
        domains: Optional[Sequence[str]] = None,
        limit: int = 0,
        shuffle_seed: Optional[int] = None,
        use_gt: bool = False,
    ):
        rows = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
        if domains is not None:
            keep = set(domains)
            rows = [r for r in rows if r.get('domain') in keep]
        if shuffle_seed is not None:
            rng = np.random.default_rng(shuffle_seed)
            idx = rng.permutation(len(rows)).tolist()
            rows = [rows[i] for i in idx]
        if limit and limit > 0:
            rows = rows[:limit]
        if not rows:
            raise RuntimeError(f'empty distill dataset: {manifest_path}, domains={domains}')
        self.rows = rows
        self.cfg = cfg
        self.use_gt = bool(use_gt)
        self.mean = torch.tensor(cfg.INPUT.PIXEL_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(cfg.INPUT.PIXEL_STD, dtype=torch.float32).view(3, 1, 1)
        self.min_size = int(cfg.INPUT.MIN_SIZE_TEST)
        self.max_size = int(cfg.INPUT.MAX_SIZE_TEST)
        self.to_bgr255 = bool(cfg.INPUT.TO_BGR255)

    def __len__(self):
        return len(self.rows)

    def _resize(self, im: Image.Image, boxes: np.ndarray) -> Tuple[Image.Image, np.ndarray, Tuple[int, int]]:
        w, h = im.size
        short = min(w, h)
        long = max(w, h)
        scale = self.min_size / max(short, 1)
        if long * scale > self.max_size:
            scale = self.max_size / max(long, 1)
        new_w = max(16, int(round(w * scale)))
        new_h = max(16, int(round(h * scale)))
        im = TF.resize(im, [new_h, new_w])
        if boxes.size:
            boxes = boxes.copy()
            boxes[:, [0, 2]] *= new_w / w
            boxes[:, [1, 3]] *= new_h / h
        return im, boxes, (new_w, new_h)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        boxes = np.asarray(row.get('boxes', []), dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(row.get('labels', []), dtype=np.int64)
        with Image.open(row['image']) as im:
            im = im.convert('RGB')
            im, boxes, _ = self._resize(im, boxes)
            rgb = TF.to_tensor(im)
        glip_x = rgb * 255.0 if self.to_bgr255 else rgb[[2, 1, 0]]
        glip_x = (glip_x - self.mean) / self.std
        target = {
            'boxes': torch.as_tensor(boxes if self.use_gt else np.zeros((0, 4), dtype=np.float32), dtype=torch.float32),
            'labels': torch.as_tensor(labels if self.use_gt else np.zeros((0,), dtype=np.int64), dtype=torch.int64),
            'image_id': torch.tensor([int(row.get('image_id', idx))], dtype=torch.int64),
            'domain': row.get('domain', ''),
        }
        return rgb, glip_x, target


def make_student(num_classes: int = NUM_CLASSES_WITH_BG):
    model = fasterrcnn_mobilenet_v3_large_fpn(pretrained=False, pretrained_backbone=False)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def targets_to_device(targets: Sequence[Dict[str, torch.Tensor]], device: torch.device):
    out = []
    for t in targets:
        out.append({k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()})
    return out


@torch.no_grad()
def build_pseudo_targets(teacher, glip_images, cfg, device, threshold: float, max_boxes: int):
    preds = glip_predict(teacher, glip_images, cfg, device, score_thr=threshold)
    targets = []
    kept_scores: List[float] = []
    for pred in preds:
        scores = pred['scores']
        if max_boxes > 0 and scores.numel() > max_boxes:
            idx = torch.argsort(scores, descending=True)[:max_boxes]
            boxes = pred['boxes'][idx]
            labels = pred['labels'][idx]
            scores = scores[idx]
        else:
            boxes = pred['boxes']
            labels = pred['labels']
        kept_scores.extend(scores.tolist())
        targets.append({
            'boxes': boxes.to(device),
            'labels': labels.to(device),
        })
    total = sum(int(t['labels'].numel()) for t in targets)
    return targets, total, float(np.mean(kept_scores)) if kept_scores else 0.0


def ap_from_pr(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


@torch.no_grad()
def evaluate_student_map50(model, loader, device, score_thr: float = 0.05, max_batches: int = 0):
    was_training = model.training
    model.eval()
    try:
        gt_by_cls = {c: {} for c in range(1, NUM_CLASSES_WITH_BG)}
        pred_by_cls = {c: [] for c in range(1, NUM_CLASSES_WITH_BG)}
        image_count = 0
        for bi, (student_images, _, targets) in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            images = [x.to(device) for x in student_images]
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
            aps.append(ap_from_pr(tp_c / max(float(npos), 1.0), tp_c / np.maximum(tp_c + fp_c, 1e-6)))
        return {'map50': float(np.mean(aps)) if aps else 0.0, 'num_eval_images': float(image_count)}
    finally:
        model.train(was_training)


def main() -> None:
    seed_all(int(os.environ.get('DA_SEED', '1')))
    torch.set_num_threads(int(os.environ.get('DA_TORCH_THREADS', '4')))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = load_glip_cfg(device=str(device))

    train_manifest = Path(os.environ.get('DA_TRAIN_MANIFEST', str(WORK_ROOT / 'manifests' / 'train_manifest.json')))
    val_manifest = Path(os.environ.get('DA_VAL_MANIFEST', str(WORK_ROOT / 'manifests' / 'val_manifest.json')))
    domains = [x.strip() for x in os.environ.get('DA_DISTILL_DOMAINS', 'daytime,cloudy,rain,snow,night').split(',') if x.strip()]
    val_domains = [x.strip() for x in os.environ.get('DA_DISTILL_VAL_DOMAINS', 'daytime,cloudy,rain,snow,night').split(',') if x.strip()]
    train_limit = int(os.environ.get('DA_DISTILL_TRAIN_LIMIT', '2000'))
    val_limit = int(os.environ.get('DA_DISTILL_VAL_LIMIT', '400'))
    batch_size = int(os.environ.get('DA_DISTILL_BATCH_SIZE', '1'))
    epochs = int(os.environ.get('DA_DISTILL_EPOCHS', '1'))
    lr = float(os.environ.get('DA_DISTILL_LR', '0.002'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '2'))
    pseudo_thr = float(os.environ.get('DA_DISTILL_PSEUDO_THRESH', '0.35'))
    max_boxes = int(os.environ.get('DA_DISTILL_MAX_BOXES', '60'))
    eval_every = int(os.environ.get('DA_DISTILL_EVAL_EVERY', '200'))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)

    train_ds = DistillBDDPairDataset(train_manifest, cfg, domains=domains, limit=train_limit, shuffle_seed=1, use_gt=False)
    val_ds = DistillBDDPairDataset(val_manifest, cfg, domains=val_domains, limit=val_limit, shuffle_seed=2, use_gt=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=collate_fn)

    teacher = make_glip_model(cfg=cfg, device=device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    student = make_student().to(device)
    optimizer = torch.optim.SGD([p for p in student.parameters() if p.requires_grad], lr=lr, momentum=0.9, weight_decay=float(os.environ.get('DA_DISTILL_WEIGHT_DECAY', '1e-4')))

    best_map = -1.0
    rows = []
    global_step = 0
    start = time.time()
    for epoch in range(1, epochs + 1):
        student.train()
        for student_images, glip_images, _ in train_loader:
            global_step += 1
            pseudo_targets, num_pseudo, mean_score = build_pseudo_targets(teacher, glip_images, cfg, device, pseudo_thr, max_boxes)
            if num_pseudo == 0:
                continue
            student_images = [x.to(device) for x in student_images]
            loss_dict = student(student_images, pseudo_targets)
            loss = sum(v for v in loss_dict.values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), float(os.environ.get('DA_DISTILL_CLIP_GRAD', '5.0')))
            optimizer.step()
            row = {
                'epoch': epoch,
                'step': global_step,
                'loss': float(loss.detach().cpu()),
                'num_pseudo': num_pseudo,
                'pseudo_score': mean_score,
                'elapsed_s': time.time() - start,
            }
            rows.append(row)
            if global_step % int(os.environ.get('DA_LOG_EVERY', '20')) == 0:
                print(json.dumps(row, ensure_ascii=False))
            if eval_every > 0 and global_step % eval_every == 0:
                metrics = evaluate_student_map50(student, val_loader, device, max_batches=int(os.environ.get('DA_DISTILL_EVAL_MAX_BATCHES', '0')))
                print(f'eval step={global_step} map50={metrics["map50"]:.4f}')
                if metrics['map50'] >= best_map:
                    best_map = metrics['map50']
                    torch.save({'model': student.state_dict(), 'map50': best_map, 'step': global_step, 'classes': BDD_CLASSES}, OUT_CKPT)
                    print(f'saved: {OUT_CKPT}')
                student.train()
    metrics = evaluate_student_map50(student, val_loader, device, max_batches=int(os.environ.get('DA_DISTILL_EVAL_MAX_BATCHES', '0')))
    if metrics['map50'] >= best_map:
        best_map = metrics['map50']
        torch.save({'model': student.state_dict(), 'map50': best_map, 'step': global_step, 'classes': BDD_CLASSES}, OUT_CKPT)
    with (OUT_DIR / 'distill_log.csv').open('w', newline='', encoding='utf-8') as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        'student_ckpt': str(OUT_CKPT),
        'best_map50': best_map,
        'last_map50': metrics['map50'],
        'train_domains': domains,
        'val_domains': val_domains,
        'train_limit': train_limit,
        'val_limit': val_limit,
        'teacher': os.environ.get('DA_GLIP_WEIGHT', ''),
    }
    (OUT_DIR / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
