"""Shared data, models, and adaptation utilities for AG News drift experiments.

The target labels are deliberately used only for evaluation.  Online adaptation
uses confidence-filtered pseudo labels plus clean-source replay, matching the
unsupervised DA protocol used by the other experiments in this repository.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.utils.data import Dataset

ARCHITECTURES = ("textcnn", "charcnn", "bilstm", "bigru", "bert", "roberta")
DOMAINS = ("clean", "word_mask", "token_drop", "headline")
LABELS = ("World", "Sports", "Business", "Sci/Tech")


def validate_architecture(name: str) -> str:
    name = name.lower().replace("-base", "")
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {name!r}; choose one of {ARCHITECTURES}")
    return name


def resolve_backbone(architecture: str, requested: Optional[str] = None) -> str:
    """Prefer a downloaded local backbone so later experiments run offline."""
    architecture = validate_architecture(architecture)
    if requested:
        return requested
    model_name = "bert-base-uncased" if architecture == "bert" else "roberta-base"
    local_root = Path(os.getenv("DA_LOCAL_MODEL_ROOT", "checkpoints/backbones"))
    local_path = local_root / model_name
    return str(local_path) if local_path.is_dir() else model_name


def load_ag_news(cache_dir: str):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Missing dependency 'datasets'. Run the installation command in README.md.") from exc
    ds = load_dataset("ag_news", cache_dir=cache_dir)
    return ds["train"], ds["test"]


def _words(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9']+|[^\w\s]", text.lower())


def apply_domain(text: str, domain: str) -> str:
    """Deterministic lexical corruptions create four AG News target domains."""
    domain = str(domain)
    if domain == "clean":
        return text
    words = text.split()
    digest = int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)
    if domain == "word_mask":
        return " ".join("[MASK]" if (i + digest) % 5 == 0 else w for i, w in enumerate(words))
    if domain == "token_drop":
        kept = [w for i, w in enumerate(words) if (i + digest) % 4 != 0]
        return " ".join(kept) if kept else text.split()[0]
    if domain == "headline":
        # Headline-only news is a realistic information-loss/domain-shift case.
        return " ".join(words[: min(18, max(5, len(words) // 3))])
    raise ValueError(f"Unknown target domain: {domain}")


@dataclass
class Vocabulary:
    stoi: Dict[str, int]
    max_len: int = 128
    char_level: bool = False

    PAD = 0
    UNK = 1
    MASK = 2

    @classmethod
    def build(cls, texts: Iterable[str], max_size: int = 30000, max_len: int = 128, char_level: bool = False):
        if char_level:
            alphabet = [chr(i) for i in range(32, 127)]
            return cls({ch: i + 3 for i, ch in enumerate(alphabet)}, max_len=max_len, char_level=True)
        counts: Dict[str, int] = {}
        for text in texts:
            for token in _words(text):
                counts[token] = counts.get(token, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: max_size - 3]
        return cls({token: i + 3 for i, (token, _) in enumerate(ranked)}, max_len=max_len)

    def encode(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = list(text.lower()) if self.char_level else _words(text)
        ids = [self.stoi.get(t, self.UNK) for t in tokens[: self.max_len]]
        if not ids:
            ids = [self.UNK]
        mask = [1] * len(ids)
        ids += [self.PAD] * (self.max_len - len(ids))
        mask += [0] * (self.max_len - len(mask))
        return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long)

    def state(self) -> Dict:
        return {"stoi": self.stoi, "max_len": self.max_len, "char_level": self.char_level}

    @classmethod
    def from_state(cls, state: Dict):
        return cls(**state)


class AGNewsDataset(Dataset):
    def __init__(self, split, domain: str, tokenizer=None, vocab: Optional[Vocabulary] = None, indices=None):
        self.split = split
        self.domain = domain
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.indices = list(range(len(split))) if indices is None else list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        item = self.split[int(self.indices[index])]
        text = apply_domain(item["text"], self.domain)
        if self.tokenizer is not None:
            enc = self.tokenizer(text, max_length=128, truncation=True, padding="max_length", return_tensors=None)
            return {"input_ids": torch.tensor(enc["input_ids"]),
                    "attention_mask": torch.tensor(enc["attention_mask"]),
                    "labels": torch.tensor(int(item["label"]), dtype=torch.long)}
        input_ids, attention_mask = self.vocab.encode(text)
        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "labels": torch.tensor(int(item["label"]), dtype=torch.long)}


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 256, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(256, 128, k) for k in (3, 4, 5)])
        self.dropout = nn.Dropout(0.35)
        self.classifier = nn.Linear(384, 4)

    def forward(self, input_ids, attention_mask=None):
        x = self.embedding(input_ids).transpose(1, 2)
        x = torch.cat([torch.relu(conv(x)).amax(dim=2) for conv in self.convs], dim=1)
        return self.classifier(self.dropout(x))


class CharCNN(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 96, padding_idx=0)
        self.features = nn.Sequential(
            nn.Conv1d(96, 192, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(192, 192, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(192, 256, 3, padding=1), nn.ReLU(),
            nn.Conv1d(256, 256, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool1d(1),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(256, 4))

    def forward(self, input_ids, attention_mask=None):
        return self.classifier(self.features(self.embedding(input_ids).transpose(1, 2)).squeeze(-1))


class BiRecurrent(nn.Module):
    def __init__(self, vocab_size: int, cell: str):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 256, padding_idx=0)
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(256, 256, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.classifier = nn.Sequential(nn.Dropout(0.35), nn.Linear(512, 4))

    def forward(self, input_ids, attention_mask=None):
        x, _ = self.rnn(self.embedding(input_ids))
        if attention_mask is None:
            pooled = x.mean(dim=1)
        else:
            m = attention_mask.unsqueeze(-1).float()
            pooled = (x * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        return self.classifier(pooled)


class HFClassifier(nn.Module):
    def __init__(self, checkpoint: str):
        super().__init__()
        from transformers import AutoModelForSequenceClassification
        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=4)
        except OSError as exc:
            raise RuntimeError(
                f"Cannot load transformer backbone {checkpoint!r}. Download it once with "
                "the download_backbones module, then set DA_LOCAL_MODEL_ROOT to its models directory."
            ) from exc
        self.classifier = self.model.classifier

    def forward(self, input_ids, attention_mask=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def build_model(architecture: str, vocab: Optional[Vocabulary] = None, backbone: Optional[str] = None):
    architecture = validate_architecture(architecture)
    if architecture == "bert":
        return HFClassifier(backbone or "bert-base-uncased")
    if architecture == "roberta":
        return HFClassifier(backbone or "roberta-base")
    if vocab is None:
        raise ValueError("A vocabulary is required for CNN/RNN/LSTM models")
    size = len(vocab.stoi) + 3
    if architecture == "textcnn":
        return TextCNN(size)
    if architecture == "charcnn":
        return CharCNN(size)
    return BiRecurrent(size, "lstm" if architecture == "bilstm" else "gru")


def is_transformer(architecture: str) -> bool:
    return validate_architecture(architecture) in {"bert", "roberta"}


def make_tokenizer(architecture: str, backbone: Optional[str] = None):
    if not is_transformer(architecture):
        return None
    from transformers import AutoTokenizer
    checkpoint = resolve_backbone(architecture, backbone)
    try:
        return AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
    except OSError as exc:
        raise RuntimeError(
            f"Cannot load tokenizer {checkpoint!r}. Download it once with "
            "the download_backbones module, then set DA_LOCAL_MODEL_ROOT to its models directory."
        ) from exc


def configure_adaptation(model: nn.Module, architecture: str, action: str) -> List[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad = False
    if action == "A0":
        return []
    for p in model.classifier.parameters():
        p.requires_grad = True
    if action == "A2":
        if is_transformer(architecture):
            base = model.model.base_model
            layers = getattr(getattr(base, "encoder", None), "layer", [])
            for layer in list(layers)[-2:]:
                for p in layer.parameters(): p.requires_grad = True
        else:
            tail = getattr(model, "rnn", None) or getattr(model, "features", None) or getattr(model, "convs", None)
            if tail is not None:
                for p in tail.parameters(): p.requires_grad = True
    elif action == "A3":
        for p in model.parameters(): p.requires_grad = True
    return [p for p in model.parameters() if p.requires_grad]


def action_for_risk(risk: float) -> str:
    return "A0" if risk < 0.18 else "A1" if risk < 0.34 else "A2" if risk < 0.50 else "A3"


def action_steps(action: str) -> int:
    return {"A0": 0, "A1": 5, "A2": 12, "A3": 24}[action]
