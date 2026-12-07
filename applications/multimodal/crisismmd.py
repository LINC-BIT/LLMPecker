from __future__ import annotations

import csv
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import BertTokenizerFast, ViltConfig, ViltForMaskedLM, ViltImageProcessor, ViltProcessor

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DATA_ROOT_DEFAULT = "data/raw/crisismmd"
CRISIS_ROOT_DEFAULT = str(Path(DATA_ROOT_DEFAULT) / "CrisisMMD_v2.0")
SPLIT_ROOT_DEFAULT = str(Path(DATA_ROOT_DEFAULT) / "crisismmd_datasplit_agreed_label")
MODEL_ROOT_DEFAULT = str(Path("checkpoints/backbones/vilt_b32"))
SOURCE_CKPT_DEFAULT = str(Path("checkpoints/multimodal/source_vilt_crisismmd.pt"))

TASK_FILE_PREFIX = "task_humanitarian_text_img_agreed_lab"
LABELS = [
    "not_humanitarian",
    "other_relevant_information",
    "rescue_volunteering_or_donation_effort",
    "infrastructure_and_utility_damage",
    "affected_individuals",
]
LABEL_TO_ID = {v: i for i, v in enumerate(LABELS)}
NUM_LABELS = len(LABELS)

DEFAULT_SOURCE_EVENTS = ["iraq_iran_earthquake", "mexico_earthquake"]
DEFAULT_TARGET_EVENTS = ["srilanka_floods", "california_wildfires", "hurricane_harvey"]
EVENT_ALIAS = {
    "earthquake": ["iraq_iran_earthquake", "mexico_earthquake"],
    "flood": ["srilanka_floods"],
    "wildfire": ["california_wildfires"],
    "explosion": [],
    "hurricane": ["hurricane_harvey", "hurricane_irma", "hurricane_maria"],
}


def set_seed(seed: int = 1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _resolve_file(root: str, candidates: Sequence[str]) -> str:
    for name in candidates:
        path = os.path.join(root, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"missing required file under {root}: {candidates}")


def load_vilt_processor(model_root: str = MODEL_ROOT_DEFAULT) -> ViltProcessor:
    preproc_path = _resolve_file(model_root, ["preprocessor_config.json"])
    tok_file = _resolve_file(model_root, ["tokenizer.json", "tokenizer (1).json"])
    vocab_file = _resolve_file(model_root, ["vocab.txt", "vocab (1).txt"])
    with open(preproc_path, "r", encoding="utf-8") as f:
        image_cfg = json.load(f)
    image_processor = ViltImageProcessor(**image_cfg)
    tokenizer = BertTokenizerFast(tokenizer_file=tok_file, vocab_file=vocab_file)
    return ViltProcessor(image_processor=image_processor, tokenizer=tokenizer)


class CrisisMMDViltClassifier(nn.Module):
    def __init__(self, model_root: str = MODEL_ROOT_DEFAULT, num_labels: int = NUM_LABELS):
        super().__init__()
        config_path = _resolve_file(model_root, ["config.json", "config (1).json"])
        state_path = _resolve_file(model_root, ["pytorch_model.bin", "pytorch_model (1).bin"])
        cfg = ViltConfig.from_json_file(config_path)
        self.backbone = ViltForMaskedLM(cfg)
        state = torch.load(state_path, map_location="cpu")
        self.backbone.load_state_dict(state, strict=False)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(cfg.hidden_size, int(num_labels))

    def forward(self, input_ids, attention_mask, pixel_values, pixel_mask):
        out = self.backbone.vilt(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
            return_dict=True,
        )
        pooled = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0]
        return self.classifier(self.dropout(pooled))


def _read_split(split_root: str, split: str) -> List[Dict]:
    path = Path(split_root) / f"{TASK_FILE_PREFIX}_{split}.tsv"
    if not path.exists():
        raise FileNotFoundError(path)
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            label = str(r.get("label", "")).strip()
            if label not in LABEL_TO_ID:
                continue
            image_rel = str(r.get("image", "")).strip()
            image_path = str(Path(CRISIS_ROOT_DEFAULT) / image_rel)
            rows.append(
                {
                    "event_name": str(r.get("event_name", "")).strip(),
                    "tweet_id": str(r.get("tweet_id", "")),
                    "image_id": str(r.get("image_id", "")),
                    "text": str(r.get("tweet_text", "")),
                    "image": image_path,
                    "label_text": label,
                    "label": int(LABEL_TO_ID[label]),
                    "domain": str(r.get("event_name", "")).strip(),
                }
            )
    return [r for r in rows if os.path.exists(r["image"])]


def parse_events(value: str | None, default: Sequence[str]) -> List[str]:
    if not value:
        return list(default)
    out: List[str] = []
    for item in value.split(","):
        key = item.strip()
        if not key:
            continue
        if key in EVENT_ALIAS and EVENT_ALIAS[key]:
            out.extend(EVENT_ALIAS[key])
        else:
            out.append(key)
    seen = set()
    uniq = []
    for e in out:
        if e not in seen:
            seen.add(e)
            uniq.append(e)
    return uniq


def load_crisismmd_rows(split_root: str, splits: Sequence[str], events: Sequence[str] | None = None) -> List[Dict]:
    rows: List[Dict] = []
    for split in splits:
        rows.extend(_read_split(split_root, split))
    if events is not None:
        event_set = set(events)
        rows = [r for r in rows if r["event_name"] in event_set]
    if not rows:
        raise RuntimeError(f"empty CrisisMMD rows for splits={splits}, events={events}")
    return rows


def sample_rows(rows: Sequence[Dict], n: int, seed: int) -> List[Dict]:
    rows = list(rows)
    if n <= 0 or n >= len(rows):
        return rows
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(rows), size=min(int(n), len(rows)), replace=False).tolist()
    return [rows[i] for i in idx]


def split_rows_for_offline_online(rows: Sequence[Dict], offline_ratio: float, seed: int) -> tuple[List[Dict], List[Dict]]:
    rows = list(rows)
    if len(rows) <= 1:
        return rows, rows
    rng = np.random.RandomState(seed)
    idx = np.arange(len(rows))
    rng.shuffle(idx)
    cut = int(round(len(rows) * float(offline_ratio)))
    cut = min(max(cut, 1), len(rows) - 1)
    offline = set(idx[:cut].tolist())
    return [rows[i] for i in range(len(rows)) if i in offline], [rows[i] for i in range(len(rows)) if i not in offline]


class CrisisMMDDataset(Dataset):
    def __init__(self, rows: Sequence[Dict]):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        image = Image.open(row["image"]).convert("RGB")
        return {
            "image": image,
            "text": str(row["text"]),
            "label": int(row["label"]),
            "domain": str(row.get("domain", "")),
            "event_name": str(row.get("event_name", "")),
            "label_text": str(row.get("label_text", "")),
            "image_id": str(row.get("image_id", "")),
        }


def collate_crisismmd(batch: Sequence[Dict], processor: ViltProcessor):
    enc = processor(
        images=[x["image"] for x in batch],
        text=[x["text"] for x in batch],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=min(int(os.environ.get("CL_TEXT_MAX_LEN", "40")), 40),
    )
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "pixel_values": enc["pixel_values"],
        "pixel_mask": enc["pixel_mask"],
        "labels": torch.tensor([int(x["label"]) for x in batch], dtype=torch.long),
        "domain": [x["domain"] for x in batch],
        "event_name": [x["event_name"] for x in batch],
        "label_text": [x["label_text"] for x in batch],
    }


def make_dataloader(rows: Sequence[Dict], batch_size: int, workers: int, shuffle: bool, processor: ViltProcessor):
    return DataLoader(
        CrisisMMDDataset(rows),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        collate_fn=lambda batch: collate_crisismmd(batch, processor),
    )


def sample_subset(dataset, n: int, seed: int):
    n = min(int(n), len(dataset))
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(dataset), size=n, replace=False).tolist()
    return Subset(dataset, idx)


def supervised_step(model: nn.Module, batch: Dict, device: torch.device) -> torch.Tensor:
    logits = model(
        input_ids=batch["input_ids"].to(device, non_blocking=True),
        attention_mask=batch["attention_mask"].to(device, non_blocking=True),
        pixel_values=batch["pixel_values"].to(device, non_blocking=True),
        pixel_mask=batch["pixel_mask"].to(device, non_blocking=True),
    )
    labels = batch["labels"].to(device, non_blocking=True)
    return torch.nn.functional.cross_entropy(logits, labels)


def evaluate_metrics(model: nn.Module, loader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    tp = np.zeros(NUM_LABELS, dtype=np.float64)
    fp = np.zeros(NUM_LABELS, dtype=np.float64)
    fn = np.zeros(NUM_LABELS, dtype=np.float64)
    with torch.no_grad():
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device, non_blocking=True),
                attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                pixel_values=batch["pixel_values"].to(device, non_blocking=True),
                pixel_mask=batch["pixel_mask"].to(device, non_blocking=True),
            )
            y = batch["labels"].to(device, non_blocking=True)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
            yp = pred.detach().cpu().numpy()
            yt = y.detach().cpu().numpy()
            for k in range(NUM_LABELS):
                tp[k] += float(((yp == k) & (yt == k)).sum())
                fp[k] += float(((yp == k) & (yt != k)).sum())
                fn[k] += float(((yp != k) & (yt == k)).sum())
    precision = tp / np.maximum(tp + fp, 1e-9)
    recall = tp / np.maximum(tp + fn, 1e-9)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return {"acc": float(correct / max(total, 1)), "macro_f1": float(np.mean(f1)), "num_samples": float(total)}


def evaluate_accuracy(model: nn.Module, loader, device: torch.device) -> float:
    return evaluate_metrics(model, loader, device)["acc"]


def save_checkpoint(path: str, model: nn.Module, meta: Dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "meta": meta, "num_labels": NUM_LABELS, "labels": LABELS}, path)


def load_source_checkpoint(ckpt_path: str, device: torch.device, model_root: str = MODEL_ROOT_DEFAULT) -> CrisisMMDViltClassifier:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"source checkpoint not found: {ckpt_path}")
    model = CrisisMMDViltClassifier(model_root=model_root, num_labels=NUM_LABELS)
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["model_state_dict"], strict=False)
    model.to(device)
    return model


def iter_infinite(loader: Iterable):
    while True:
        for batch in loader:
            yield batch


@dataclass
class BlockProfile:
    idx: int
    gain: float
    cost: float
    stability: float


def default_block_profiles(num_blocks: int = 12) -> List[BlockProfile]:
    out = []
    for i in range(num_blocks):
        depth = (i + 1) / float(num_blocks)
        out.append(BlockProfile(idx=i, gain=0.35 + 0.75 * depth, cost=0.40 + 0.45 * depth, stability=1.0 - 0.45 * depth))
    return out


def select_blocks_by_budget(robust_risk: float, budget: int, profiles: Sequence[BlockProfile] | None = None) -> List[int]:
    profiles = list(profiles or default_block_profiles())
    scored = []
    for p in profiles:
        utility = (p.gain * (1.0 + 0.25 * min(float(robust_risk), 3.0)) * p.stability) / max(p.cost, 1e-6)
        scored.append((utility, p.idx))
    scored.sort(reverse=True)
    return sorted([int(idx) for _, idx in scored[: max(0, int(budget))]])


def freeze_for_blocks(model: CrisisMMDViltClassifier, block_indices: Sequence[int], train_classifier: bool = True):
    for p in model.parameters():
        p.requires_grad = False
    for idx in block_indices:
        blk = model.backbone.vilt.encoder.layer[int(idx)]
        for p in blk.parameters():
            p.requires_grad = True
    if train_classifier:
        for p in model.classifier.parameters():
            p.requires_grad = True




class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.scaling = float(alpha) / max(float(rank), 1.0)
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.zeros(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.lora_A.to(dtype=x.dtype)
        b = self.lora_B.to(dtype=x.dtype)
        return self.base(x) + (self.dropout(x) @ a.t() @ b.t()) * self.scaling


def _replace_linear_with_lora(module: nn.Module, target_names: set, rank: int, alpha: float, dropout: float):
    for child_name, child in list(module.named_children()):
        if child_name in target_names and isinstance(child, nn.Linear):
            setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
        else:
            _replace_linear_with_lora(child, target_names, rank, alpha, dropout)


def inject_lora(
    model: CrisisMMDViltClassifier,
    last_n_blocks: int,
    rank: int,
    alpha: float,
    dropout: float,
    target_modules: Sequence[str],
) -> None:
    for p in model.parameters():
        p.requires_grad = False
    target_names = set(target_modules)
    blocks = model.backbone.vilt.encoder.layer
    for blk in blocks[-max(1, int(last_n_blocks)):]:
        _replace_linear_with_lora(blk, target_names, rank, alpha, dropout)

def collect_window_statistics(model: nn.Module, loader, device: torch.device, rows: Sequence[Dict], max_batches: int = 4) -> Dict[str, float]:
    model.eval()
    confs = []
    ents = []
    margins = []
    pred_hist = np.zeros(NUM_LABELS, dtype=np.float64)
    labels = [int(r["label"]) for r in rows]
    label_hist = np.bincount(labels, minlength=NUM_LABELS).astype(np.float64) if labels else np.ones(NUM_LABELS)
    label_hist = label_hist / max(label_hist.sum(), 1.0)
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            logits = model(
                input_ids=batch["input_ids"].to(device, non_blocking=True),
                attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                pixel_values=batch["pixel_values"].to(device, non_blocking=True),
                pixel_mask=batch["pixel_mask"].to(device, non_blocking=True),
            )
            probs = torch.softmax(logits, dim=1)
            top2 = torch.topk(probs, k=min(2, probs.size(1)), dim=1).values
            conf = top2[:, 0]
            margin = top2[:, 0] - top2[:, 1] if top2.size(1) > 1 else top2[:, 0]
            entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1) / math.log(probs.size(1))
            confs.extend(conf.detach().cpu().tolist())
            ents.extend(entropy.detach().cpu().tolist())
            margins.extend(margin.detach().cpu().tolist())
            pred = probs.argmax(dim=1).detach().cpu().numpy()
            for k in range(NUM_LABELS):
                pred_hist[k] += float((pred == k).sum())
            if bi + 1 >= max_batches:
                break
    pred_hist = pred_hist / max(pred_hist.sum(), 1.0)
    mean_conf = float(np.mean(confs)) if confs else 0.0
    mean_entropy = float(np.mean(ents)) if ents else 1.0
    mean_margin = float(np.mean(margins)) if margins else 0.0
    label_shift = float(np.abs(label_hist - (np.ones(NUM_LABELS) / NUM_LABELS)).sum() / 2.0)
    pred_shift = float(np.abs(pred_hist - label_hist).sum() / 2.0)
    uncertainty = float(np.clip(max(1.0 - mean_conf, mean_entropy), 0.0, 1.0))
    severity = float(np.clip(0.45 * uncertainty + 0.25 * label_shift + 0.20 * pred_shift + 0.10 * (1.0 - mean_margin), 0.0, 1.0))
    stats = {
        "severity": severity,
        "uncertainty": uncertainty,
        "mean_conf": mean_conf,
        "mean_entropy": mean_entropy,
        "mean_margin": mean_margin,
        "label_shift": label_shift,
        "pred_shift": pred_shift,
    }
    for k in range(NUM_LABELS):
        stats[f"label_ratio_{k}"] = float(label_hist[k])
        stats[f"pred_ratio_{k}"] = float(pred_hist[k])
    return stats
