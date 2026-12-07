#!/usr/bin/env python3
"""Source-domain training for one AG News architecture."""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .text_data import (AGNewsDataset, Vocabulary, build_model, is_transformer, load_ag_news,
                            make_tokenizer, resolve_backbone, validate_architecture)



def evaluate(model, loader, device):
    model.eval(); correct = total = 0
    with torch.no_grad():
        for batch in loader:
            y = batch.pop("labels").to(device)
            logits = model(**{k: v.to(device) for k, v in batch.items()})
            correct += (logits.argmax(1) == y).sum().item(); total += y.numel()
    return correct / max(total, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--architecture", required=True, choices=["textcnn", "charcnn", "bilstm", "bigru", "bert", "roberta"])
    args = p.parse_args(); arch = validate_architecture(args.architecture)
    seed = int(os.getenv("DA_SEED", "1")); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_note = torch.cuda.get_device_name(torch.cuda.current_device()) if device.type == "cuda" else "CPU"
    print(f"[{arch}] device={device} ({device_note})")
    epochs = int(os.getenv("DA_SOURCE_EPOCHS", "3")); batch_size = int(os.getenv("DA_BATCH_SIZE", "32"))
    train_n = int(os.getenv("DA_SOURCE_TRAIN_SAMPLES", "120000")); eval_n = int(os.getenv("DA_SOURCE_EVAL_SAMPLES", "7600"))
    workers = int(os.getenv("DA_NUM_WORKERS", "2")); lr = float(os.getenv("DA_SOURCE_LR", "2e-4" if is_transformer(arch) else "1e-3"))
    if min(epochs, batch_size, train_n, eval_n) < 1:
        p.error("Epochs, batch size, and train/eval sample counts must be positive")
    train, test = load_ag_news(os.getenv("DA_AGNEWS_CACHE", "data/raw/generalization/ag_news"))
    rng = np.random.RandomState(seed)
    train_idx = rng.choice(len(train), min(train_n, len(train)), replace=False)
    test_idx = rng.choice(len(test), min(eval_n, len(test)), replace=False)
    vocab = None; tokenizer = None; backbone = None
    if is_transformer(arch):
        backbone = resolve_backbone(arch, os.getenv("DA_HF_BACKBONE"))
        tokenizer = make_tokenizer(arch, backbone)
    else:
        char_level = arch == "charcnn"; max_len = 256 if char_level else 128
        vocab = Vocabulary.build((train[int(i)]["text"] for i in train_idx), max_len=max_len, char_level=char_level)
    train_ds = AGNewsDataset(train, "clean", tokenizer=tokenizer, vocab=vocab, indices=train_idx)
    test_ds = AGNewsDataset(test, "clean", tokenizer=tokenizer, vocab=vocab, indices=test_idx)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, num_workers=workers, pin_memory=True)
    model = build_model(arch, vocab, backbone).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best_acc = -1.0; best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            y = batch.pop("labels").to(device)
            logits = model(**{k: v.to(device) for k, v in batch.items()})
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        acc = evaluate(model, test_loader, device)
        print(f"[{arch}] epoch={epoch}/{epochs} clean_test_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    default_path = Path("checkpoints/generalization/architectures") / f"source_{arch}_agnews.pt"
    path = Path(os.getenv("DA_SOURCE_CKPT_OUT", str(default_path)))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"architecture": arch, "backbone": backbone, "vocab": None if vocab is None else vocab.state(),
                "model_state_dict": best_state, "best_clean_test_acc": best_acc, "epochs": epochs,
                "train_samples": len(train_idx)}, path)
    print(path)
    print(json.dumps({"checkpoint": str(path), "best_clean_test_acc": best_acc}, indent=2))


if __name__ == "__main__":
    main()
