#!/usr/bin/env python3
"""PROCEED baseline on the AG News domain-drift stream.

The data stream, source checkpoints, replay set, pseudo-label threshold,
learning rate, adaptation steps, and clear-domain guard are aligned with the
legacy adapter.  PROCEED differs only in using previous-window feedback plus
proactive concept-delta modulation for the current window.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .proceed import ProceedConceptEncoder, ProceedTextAdapter, modulate, window_delta
from .text_data import (DOMAINS, Vocabulary, action_steps, build_model, configure_adaptation,
                            is_transformer, load_ag_news, make_tokenizer, resolve_backbone, AGNewsDataset)
from torch.utils.data import DataLoader



def indices(n, count, seed):
    return np.random.RandomState(seed).choice(n, min(n, count), replace=False).tolist()


def make_loader(split, domain, tokenizer, vocab, count, batch_size, workers, seed, shuffle=False):
    ds = AGNewsDataset(split, domain, tokenizer=tokenizer, vocab=vocab, indices=indices(len(split), count, seed))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=True)


def evaluate(model, data_loader, device, scales=None):
    model.eval(); correct = total = 0; confidence = 0.0
    with torch.no_grad():
        for batch in data_loader:
            labels = batch.pop("labels").to(device)
            logits = modulate(model(**{key: value.to(device) for key, value in batch.items()}), scales)
            probs = logits.softmax(dim=1); correct += (probs.argmax(1) == labels).sum().item(); total += labels.numel(); confidence += probs.max(1).values.sum().item()
    return correct / max(total, 1), confidence / max(total, 1)


def infinite(data_loader):
    while True:
        for batch in data_loader:
            yield batch


def feedback_adapt(model, architecture, feedback_loader, replay_iter, device, steps, lr, threshold, lambda_src, lambda_l2, anchor):
    params = configure_adaptation(model, architecture, "A2")
    if steps <= 0 or not params: return 0.0
    model.train(); optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01); target_iter = infinite(feedback_loader); total = 0.0
    for _ in range(steps):
        target = next(target_iter); target.pop("labels")
        logits = model(**{key: value.to(device) for key, value in target.items()})
        probs = logits.softmax(1); confidence, pseudo = probs.max(1); keep = confidence >= threshold
        loss_target = F.cross_entropy(logits[keep], pseudo[keep]) if keep.any() else logits.sum() * 0.0
        replay = next(replay_iter); labels = replay.pop("labels").to(device)
        loss_source = F.cross_entropy(model(**{key: value.to(device) for key, value in replay.items()}), labels)
        loss_anchor = sum((p - anchor[name]).pow(2).mean() for name, p in model.named_parameters() if p.requires_grad)
        loss = loss_target + lambda_src * loss_source + lambda_l2 * loss_anchor
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); total += float(loss.detach())
    return total / float(steps)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--architecture", required=True, choices=["textcnn", "charcnn", "bilstm", "bigru", "bert", "roberta"])
    arch = parser.parse_args().architecture
    seed = int(os.getenv("DA_SEED", "1")); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); note = torch.cuda.get_device_name(torch.cuda.current_device()) if device.type == "cuda" else "CPU"; print(f"[{arch} PROCEED] device={device} ({note})")
    source_path = Path(os.getenv("DA_SOURCE_CKPT", str(Path("checkpoints/generalization/architectures") / f"source_{arch}_agnews.pt")))
    adapter_path = Path(os.getenv("DA_PROCEED_CKPT", str(Path("checkpoints/generalization/architectures") / f"proceed_{arch}_agnews.pt")))
    if not source_path.exists(): raise FileNotFoundError(f"Missing source checkpoint: {source_path}")
    if not adapter_path.exists(): raise FileNotFoundError(f"Missing PROCEED checkpoint: {adapter_path}; run the pretrain_proceed module first.")
    source = torch.load(source_path, map_location="cpu"); adapter_state = torch.load(adapter_path, map_location="cpu")
    vocab = None if source["vocab"] is None else Vocabulary.from_state(source["vocab"])
    saved = source.get("backbone"); backbone = saved if saved and Path(saved).is_dir() else resolve_backbone(arch)
    tokenizer = make_tokenizer(arch, backbone) if is_transformer(arch) else None
    model = build_model(arch, vocab, backbone).to(device); model.load_state_dict(source["model_state_dict"])
    config = adapter_state["config"]; previous_encoder = ProceedConceptEncoder(config["concept_dim"], config["hidden"]).to(device); current_encoder = ProceedConceptEncoder(config["concept_dim"], config["hidden"]).to(device); adapter = ProceedTextAdapter(config["concept_dim"], config["bottleneck"]).to(device)
    previous_encoder.load_state_dict(adapter_state["prev_encoder"]); current_encoder.load_state_dict(adapter_state["curr_encoder"]); adapter.load_state_dict(adapter_state["adapter"])
    for module in (previous_encoder, current_encoder, adapter): module.eval(); [setattr(parameter, "requires_grad", False) for parameter in module.parameters()]
    anchor = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    train, test = load_ag_news(os.getenv("DA_AGNEWS_CACHE", "data/raw/generalization/ag_news"))
    cycles = int(os.getenv("DA_NUM_CYCLES", "5")); windows = int(os.getenv("DA_WINDOWS_PER_DOMAIN", "2")); batch_size = int(os.getenv("DA_BATCH_SIZE", "64")); workers = int(os.getenv("DA_NUM_WORKERS", "4")); train_n = int(os.getenv("DA_TRAIN_SAMPLES_PER_WINDOW", "512")); eval_n = int(os.getenv("DA_EVAL_SAMPLES_PER_WINDOW", "512")); replay_n = int(os.getenv("DA_SOURCE_REPLAY_SAMPLES", "2048")); replay_bs = int(os.getenv("DA_SOURCE_REPLAY_BATCH", str(batch_size)))
    lr = float(os.getenv("DA_LR", "5e-4")); threshold = float(os.getenv("DA_PSEUDO_THRESH", "0.80")); lambda_src = float(os.getenv("DA_LAMBDA_SRC", "0.7")); lambda_l2 = float(os.getenv("DA_LAMBDA_L2", "1e-4")); guard = float(os.getenv("DA_CLEAR_GUARD_MAX_DROP", "0.02")); feedback_steps = int(os.getenv("DA_PROCEED_FB_STEPS", "12")); concept_batches = int(os.getenv("DA_PROCEED_CONCEPT_BATCHES", "2")); tag = os.getenv("DA_TAG", f"{arch}-proceed")
    replay_iter = infinite(make_loader(train, "clean", tokenizer, vocab, replay_n, replay_bs, workers, seed + 17, True)); clear_loader = make_loader(test, "clean", tokenizer, vocab, int(os.getenv("DA_CLEAR_GUARD_SAMPLES", str(max(eval_n, 512)))), batch_size, workers, seed + 31)
    domains = [domain for _ in range(cycles) for domain in DOMAINS for _ in range(windows)]; rows = []; previous_loader = None; previous_domain = None
    for round_id, domain in enumerate(domains):
        current_loader = make_loader(train, domain, tokenizer, vocab, train_n, batch_size, workers, seed + 1000 + round_id, True); eval_loader = make_loader(test, domain, tokenizer, vocab, eval_n, batch_size, workers, seed + 2000 + round_id)
        state = deepcopy(model.state_dict()); clear_reference, _ = evaluate(model, clear_loader, device); started = time.time(); feedback_loss = 0.0
        if previous_loader is not None: feedback_loss = feedback_adapt(model, arch, previous_loader, replay_iter, device, feedback_steps, lr, threshold, lambda_src, lambda_l2, anchor)
        base_acc, mean_confidence = evaluate(model, eval_loader, device)
        scales = None; delta_norm = 0.0
        if previous_loader is not None:
            with torch.no_grad():
                delta = window_delta(model, previous_loader, current_loader, previous_encoder, current_encoder, device, concept_batches); delta_norm = float(delta.norm()); scales = adapter.generate(delta)
        after_acc, _ = evaluate(model, eval_loader, device, scales); clear_after, _ = evaluate(model, clear_loader, device, scales)
        rollback = int(clear_after < clear_reference - guard)
        if rollback:
            model.load_state_dict(state); base_acc, mean_confidence = evaluate(model, eval_loader, device); after_acc = base_acc; clear_after = clear_reference; scales = None
        row = {"round": round_id, "target_domain": domain, "feedback_domain": previous_domain, "action": "PROCEED", "action_steps": feedback_steps if previous_loader is not None else 0, "mean_confidence": mean_confidence, "delta_norm": delta_norm, "before_acc": base_acc, "after_acc": after_acc, "delta_acc": after_acc - base_acc, "clear_before_acc": clear_reference, "clear_after_acc": clear_after, "rollback": rollback, "feedback_loss": feedback_loss, "retraining_time_s": time.time() - started}
        rows.append(row); print(f"[{arch} PROCEED round={round_id:02d}] {domain:<10} acc={base_acc:.4f}->{after_acc:.4f}{' rollback' if rollback else ''}")
        previous_loader, previous_domain = current_loader, domain
    output = Path(os.getenv("DA_RESULT_ROOT", "results/generalization/architectures")) / tag; output.mkdir(parents=True, exist_ok=True)
    with (output / "round_metrics.csv").open("w", newline="", encoding="utf-8") as handle: writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {"architecture": arch, "method": "PROCEED", "rounds": len(rows), "source_checkpoint": str(source_path), "proceed_checkpoint": str(adapter_path), "avg_before_acc": float(np.mean([row["before_acc"] for row in rows])), "avg_after_acc": float(np.mean([row["after_acc"] for row in rows])), "result_dir": str(output)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8"); print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
