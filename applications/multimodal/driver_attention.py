from __future__ import annotations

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

from utils.paths import resolve_manifest_reference

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


DATA_ROOT_DEFAULT = str(Path("data/streams/driver_attention"))
MODEL_ROOT_DEFAULT = str(Path("checkpoints/backbones/vilt_b32"))
SOURCE_CKPT_DEFAULT = str(Path("checkpoints/multimodal/source_vilt_bdda.pt"))

SOURCE_TRAIN_FILE = "source_train.jsonl"
SOURCE_VAL_FILE = "source_val.jsonl"
DOMAINS = ["cloudy", "rain", "snow", "night"]
NUM_LABELS = 3
LABEL_TEXT = ["low attention", "medium attention", "high attention"]


def load_jsonl(path: str) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                if "image" in row:
                    row["image"] = resolve_manifest_reference(row["image"], path)
                rows.append(row)
    if not rows:
        raise RuntimeError(f"empty jsonl: {path}")
    return rows


def sample_subset(dataset, n: int, seed: int):
    n = min(int(n), len(dataset))
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(dataset), size=n, replace=False).tolist()
    return Subset(dataset, idx)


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
    offline_ids = set(idx[:cut].tolist())
    offline_rows = [rows[i] for i in range(len(rows)) if i in offline_ids]
    online_rows = [rows[i] for i in range(len(rows)) if i not in offline_ids]
    return offline_rows, online_rows


class BDDAProxyDataset(Dataset):
    def __init__(self, rows: Sequence[Dict]):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        image = Image.open(row["image"]).convert("RGB")
        return {
            "image": image,
            "question": str(row["question"]),
            "label": int(row["label"]),
            "domain": str(row.get("domain", "")),
            "explanation": str(row.get("explanation", "")),
            "name": str(row.get("name", "")),
            "risk_score": float(row.get("risk_score", 0.0)),
            "vehicle_count": float(row.get("vehicle_count", 0.0)),
            "vru_count": float(row.get("vru_count", 0.0)),
            "signal_count": float(row.get("signal_count", 0.0)),
            "heavy_vehicle_count": float(row.get("heavy_vehicle_count", 0.0)),
        }


def collate_multimodal(batch: Sequence[Dict], processor: ViltProcessor):
    enc = processor(
        images=[x["image"] for x in batch],
        text=[x["question"] for x in batch],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=int(os.environ.get("DA_TEXT_MAX_LEN", "48")),
    )
    labels = torch.tensor([int(x["label"]) for x in batch], dtype=torch.long)
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "pixel_values": enc["pixel_values"],
        "pixel_mask": enc["pixel_mask"],
        "labels": labels,
        "domain": [x["domain"] for x in batch],
        "question": [x["question"] for x in batch],
        "explanation": [x["explanation"] for x in batch],
        "name": [x["name"] for x in batch],
        "risk_score": torch.tensor([float(x["risk_score"]) for x in batch], dtype=torch.float32),
        "vehicle_count": torch.tensor([float(x["vehicle_count"]) for x in batch], dtype=torch.float32),
        "vru_count": torch.tensor([float(x["vru_count"]) for x in batch], dtype=torch.float32),
        "signal_count": torch.tensor([float(x["signal_count"]) for x in batch], dtype=torch.float32),
        "heavy_vehicle_count": torch.tensor([float(x["heavy_vehicle_count"]) for x in batch], dtype=torch.float32),
    }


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


class MultimodalViltClassifier(nn.Module):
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


def make_dataloader(rows: Sequence[Dict], batch_size: int, workers: int, shuffle: bool, processor: ViltProcessor):
    ds = BDDAProxyDataset(rows)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        collate_fn=lambda batch: collate_multimodal(batch, processor),
    )


def evaluate_accuracy(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    total = 0
    correct = 0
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
    return float(correct / max(total, 1))


def supervised_step(model: nn.Module, batch: Dict, device: torch.device) -> torch.Tensor:
    logits = model(
        input_ids=batch["input_ids"].to(device, non_blocking=True),
        attention_mask=batch["attention_mask"].to(device, non_blocking=True),
        pixel_values=batch["pixel_values"].to(device, non_blocking=True),
        pixel_mask=batch["pixel_mask"].to(device, non_blocking=True),
    )
    labels = batch["labels"].to(device, non_blocking=True)
    return torch.nn.functional.cross_entropy(logits, labels)


def pseudo_label_step(model: nn.Module, batch: Dict, device: torch.device, pseudo_thresh: float) -> tuple[torch.Tensor, torch.Tensor]:
    logits = model(
        input_ids=batch["input_ids"].to(device, non_blocking=True),
        attention_mask=batch["attention_mask"].to(device, non_blocking=True),
        pixel_values=batch["pixel_values"].to(device, non_blocking=True),
        pixel_mask=batch["pixel_mask"].to(device, non_blocking=True),
    )
    probs = torch.softmax(logits, dim=1)
    conf, pseudo = probs.max(dim=1)
    mask = conf > float(pseudo_thresh)
    if mask.any():
        loss = torch.nn.functional.cross_entropy(logits[mask], pseudo[mask])
    else:
        loss = logits.sum() * 0.0
    return loss, conf.detach().mean()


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


def inject_lora(model: MultimodalViltClassifier, last_n_blocks: int, rank: int, alpha: float, dropout: float, target_modules: Sequence[str]) -> None:
    for p in model.parameters():
        p.requires_grad = False
    target_names = set(target_modules)
    blocks = model.backbone.vilt.encoder.layer
    for blk in blocks[-max(1, int(last_n_blocks)):]:
        _replace_linear_with_lora(blk, target_names, rank, alpha, dropout)


def trainable_parameters(model: nn.Module) -> List[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ".lora_A" in k or ".lora_B" in k}


def save_checkpoint(path: str, model: nn.Module, meta: Dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "meta": meta, "num_labels": NUM_LABELS}, path)


def save_lora_checkpoint(path: str, model: nn.Module, meta: Dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"lora_state_dict": lora_state_dict(model), "meta": meta}, path)


def load_source_checkpoint(ckpt_path: str, device: torch.device, model_root: str = MODEL_ROOT_DEFAULT) -> MultimodalViltClassifier:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"source checkpoint not found: {ckpt_path}")
    model = MultimodalViltClassifier(model_root=model_root, num_labels=NUM_LABELS)
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["model_state_dict"], strict=False)
    model.to(device)
    return model


def load_jsonl_dataset(data_root: str, filename: str) -> BDDAProxyDataset:
    return BDDAProxyDataset(load_jsonl(os.path.join(data_root, filename)))


def set_seed(seed: int = 1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    profiles: List[BlockProfile] = []
    for i in range(num_blocks):
        depth = (i + 1) / float(num_blocks)
        profiles.append(BlockProfile(idx=i, gain=0.35 + 0.75 * depth, cost=0.40 + 0.45 * depth, stability=1.0 - 0.6 * depth))
    return profiles


def select_blocks_by_budget(robust_risk: float, budget: int, profiles: Sequence[BlockProfile]) -> List[int]:
    selected: List[int] = []
    scored = []
    for p in profiles:
        utility = ((p.gain * (1.0 + 0.25 * min(robust_risk, 3.0))) * p.stability) / max(p.cost, 1e-6)
        scored.append((utility, p.idx))
    scored.sort(reverse=True)
    for _, idx in scored[: max(0, int(budget))]:
        selected.append(int(idx))
    return sorted(selected)


def freeze_for_blocks(model: MultimodalViltClassifier, block_indices: Sequence[int], train_classifier: bool = True):
    for p in model.parameters():
        p.requires_grad = False
    for idx in block_indices:
        blk = model.backbone.vilt.encoder.layer[int(idx)]
        for p in blk.parameters():
            p.requires_grad = True
    if train_classifier:
        for p in model.classifier.parameters():
            p.requires_grad = True


def summarize_rows(rows: Sequence[Dict]) -> Dict[str, float]:
    rows = list(rows)
    if not rows:
        return {
            "meta_risk": 0.0,
            "vehicle_density": 0.0,
            "signal_density": 0.0,
            "vru_density": 0.0,
            "heavy_vehicle_density": 0.0,
        }
    risk = np.mean([float(r.get("risk_score", 0.0)) for r in rows]) / 6.0
    vehicle = np.mean([float(r.get("vehicle_count", 0.0)) for r in rows]) / 20.0
    signal = np.mean([float(r.get("signal_count", 0.0)) for r in rows]) / 10.0
    vru = np.mean([float(r.get("vru_count", 0.0)) for r in rows]) / 2.0
    heavy = np.mean([float(r.get("heavy_vehicle_count", 0.0)) for r in rows]) / 4.0
    return {
        "meta_risk": float(np.clip(risk, 0.0, 1.0)),
        "vehicle_density": float(np.clip(vehicle, 0.0, 1.0)),
        "signal_density": float(np.clip(signal, 0.0, 1.0)),
        "vru_density": float(np.clip(vru, 0.0, 1.0)),
        "heavy_vehicle_density": float(np.clip(heavy, 0.0, 1.0)),
    }


def collect_window_statistics(model: nn.Module, loader, device: torch.device, rows: Sequence[Dict], max_batches: int = 4) -> Dict[str, float]:
    model.eval()
    mean_conf = []
    mean_entropy = []
    mean_margin = []
    pred_hist = np.zeros(NUM_LABELS, dtype=np.float64)
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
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
            mean_conf.extend(conf.detach().cpu().tolist())
            mean_entropy.extend(entropy.detach().cpu().tolist())
            mean_margin.extend(margin.detach().cpu().tolist())
            pred = probs.argmax(dim=1).detach().cpu().numpy()
            for k in range(NUM_LABELS):
                pred_hist[k] += float((pred == k).sum())
            if batch_idx + 1 >= max_batches:
                break
    pred_hist = pred_hist / max(pred_hist.sum(), 1.0)
    meta = summarize_rows(rows)
    mean_conf_v = float(np.mean(mean_conf)) if mean_conf else 0.0
    mean_entropy_v = float(np.mean(mean_entropy)) if mean_entropy else 1.0
    mean_margin_v = float(np.mean(mean_margin)) if mean_margin else 0.0
    uncertainty = float(np.clip(max(1.0 - mean_conf_v, mean_entropy_v), 0.0, 1.0))
    severity = float(np.clip(0.34 * uncertainty + 0.22 * meta["meta_risk"] + 0.16 * meta["vehicle_density"] + 0.14 * meta["signal_density"] + 0.14 * meta["vru_density"], 0.0, 1.0))
    return {
        "severity": severity,
        "uncertainty": uncertainty,
        "mean_conf": mean_conf_v,
        "mean_entropy": mean_entropy_v,
        "mean_margin": mean_margin_v,
        "pred_low_ratio": float(pred_hist[0]) if len(pred_hist) > 0 else 0.0,
        "pred_mid_ratio": float(pred_hist[1]) if len(pred_hist) > 1 else 0.0,
        "pred_high_ratio": float(pred_hist[2]) if len(pred_hist) > 2 else 0.0,
        **meta,
    }
