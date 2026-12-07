#!/usr/bin/env python3
"""Offline source-domain pretraining of one architecture's PROCEED adapter."""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .proceed import ProceedConceptEncoder, ProceedTextAdapter, feature_from_logits, modulate
from .text_data import (AGNewsDataset, DOMAINS, Vocabulary, apply_domain, build_model,
                            is_transformer, load_ag_news, make_tokenizer, resolve_backbone)



def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--architecture", required=True, choices=["textcnn", "charcnn", "bilstm", "bigru", "bert", "roberta"])
    arch = parser.parse_args().architecture
    seed = int(os.getenv("DA_SEED", "1")); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(os.getenv("DA_SOURCE_CKPT", str(Path("checkpoints/generalization/architectures") / f"source_{arch}_agnews.pt")))
    if not ckpt_path.exists(): raise FileNotFoundError(f"Missing source checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    vocab = None if checkpoint["vocab"] is None else Vocabulary.from_state(checkpoint["vocab"])
    saved = checkpoint.get("backbone"); backbone = saved if saved and Path(saved).is_dir() else resolve_backbone(arch)
    tokenizer = make_tokenizer(arch, backbone) if is_transformer(arch) else None
    model = build_model(arch, vocab, backbone).to(device); model.load_state_dict(checkpoint["model_state_dict"]); model.eval()
    for parameter in model.parameters(): parameter.requires_grad = False
    train, _ = load_ag_news(os.getenv("DA_AGNEWS_CACHE", "data/raw/generalization/ag_news"))
    batch_size = int(os.getenv("DA_BATCH_SIZE", "64")); workers = int(os.getenv("DA_NUM_WORKERS", "4")); steps = int(os.getenv("DA_PROCEED_PRETRAIN_STEPS", "800")); lr = float(os.getenv("DA_PROCEED_PRETRAIN_LR", "1e-4"))
    concept_dim = int(os.getenv("DA_PROCEED_CONCEPT_DIM", "32")); hidden = int(os.getenv("DA_PROCEED_ENCODER_HIDDEN", "64")); bottleneck = int(os.getenv("DA_PROCEED_BOTTLENECK", "24")); lambda_id = float(os.getenv("DA_PROCEED_LAMBDA_ID", "1e-3"))
    samples = int(os.getenv("DA_PROCEED_PRETRAIN_SAMPLES", "20000"))
    if min(steps, batch_size, samples) < 1:
        parser.error("Training steps, batch size, and sample count must be positive")
    indices = np.random.RandomState(seed).choice(len(train), min(len(train), samples), replace=False)
    default_path = Path("checkpoints/generalization/architectures") / f"proceed_{arch}_agnews.pt"
    output = Path(os.getenv("DA_PROCEED_CKPT_OUT", str(default_path)))
    rng = np.random.RandomState(seed + 41)
    prev_encoder = ProceedConceptEncoder(concept_dim, hidden).to(device); curr_encoder = ProceedConceptEncoder(concept_dim, hidden).to(device); adapter = ProceedTextAdapter(concept_dim, bottleneck).to(device)
    optimizer = torch.optim.AdamW(list(prev_encoder.parameters()) + list(curr_encoder.parameters()) + list(adapter.parameters()), lr=lr)
    best = float("inf")
    for step in range(1, steps + 1):
        selected = rng.choice(indices, size=batch_size, replace=len(indices) < batch_size)
        labels = torch.tensor([int(train[int(index)]["label"]) for index in selected], device=device)
        # Synthetic source drifts train the delta-to-modulation mapping; labels never enter online adaptation.
        texts = [train[int(index)]["text"] for index in selected]
        prev_text = [apply_domain(text, random.choice(("clean", "word_mask"))) for text in texts]
        curr_text = [apply_domain(text, random.choice(("word_mask", "token_drop", "headline"))) for text in texts]
        if tokenizer is not None:
            prev_batch = tokenizer(prev_text, max_length=128, truncation=True, padding="max_length", return_tensors="pt")
            curr_batch = tokenizer(curr_text, max_length=128, truncation=True, padding="max_length", return_tensors="pt")
            # Keep the common classifier interface identical across BERT and
            # RoBERTa.  BERT tokenizers additionally emit token_type_ids,
            # which this experiment's wrapper intentionally does not require.
            prev_batch = {key: value for key, value in prev_batch.items() if key in ("input_ids", "attention_mask")}
            curr_batch = {key: value for key, value in curr_batch.items() if key in ("input_ids", "attention_mask")}
        else:
            prev_ids, prev_mask = zip(*(vocab.encode(text) for text in prev_text)); curr_ids, curr_mask = zip(*(vocab.encode(text) for text in curr_text))
            prev_batch = {"input_ids": torch.stack(prev_ids), "attention_mask": torch.stack(prev_mask)}; curr_batch = {"input_ids": torch.stack(curr_ids), "attention_mask": torch.stack(curr_mask)}
        with torch.no_grad():
            prev_logits = model(**{k: v.to(device) for k, v in prev_batch.items()}); curr_logits = model(**{k: v.to(device) for k, v in curr_batch.items()})
        delta = curr_encoder(feature_from_logits(curr_logits)).mean(0) - prev_encoder(feature_from_logits(prev_logits)).mean(0)
        corrected = modulate(curr_logits, adapter.generate(delta))
        loss = F.cross_entropy(corrected, labels) + lambda_id * adapter.identity_penalty(device)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        value = float(loss.detach())
        if value < best:
            best = value
            output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"architecture": arch, "source_checkpoint": str(ckpt_path), "backbone": backbone,
                        "config": {"concept_dim": concept_dim, "hidden": hidden, "bottleneck": bottleneck},
                        "prev_encoder": prev_encoder.state_dict(), "curr_encoder": curr_encoder.state_dict(), "adapter": adapter.state_dict()}, output)
        if step == 1 or step % 100 == 0 or step == steps: print(f"[{arch} PROCEED pretrain] step={step}/{steps} loss={value:.4f}")
    print(json.dumps({"checkpoint": str(output), "best_loss": best, "steps": steps}, indent=2))


if __name__ == "__main__": main()
