#!/usr/bin/env python3
"""Legacy risk-based online adaptation on the AG News drift stream."""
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
from torch.utils.data import DataLoader

from .text_data import (AGNewsDataset, DOMAINS, Vocabulary, action_for_risk, action_steps,
                            build_model, configure_adaptation, is_transformer, load_ag_news,
                            make_tokenizer, resolve_backbone, validate_architecture)



def take_indices(n, count, seed):
    rng = np.random.RandomState(seed)
    return rng.choice(n, min(n, count), replace=False).tolist()


def loader(split, domain, tokenizer, vocab, count, batch_size, workers, seed, shuffle=False):
    ds = AGNewsDataset(split, domain, tokenizer=tokenizer, vocab=vocab, indices=take_indices(len(split), count, seed))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=True)


def accuracy_and_confidence(model, data_loader, device):
    model.eval(); correct = total = 0; confidence = 0.0
    with torch.no_grad():
        for batch in data_loader:
            labels = batch.pop("labels").to(device)
            logits = model(**{k: v.to(device) for k, v in batch.items()})
            probs = logits.softmax(dim=1); pred = probs.argmax(dim=1)
            correct += (pred == labels).sum().item(); total += labels.numel(); confidence += probs.max(dim=1).values.sum().item()
    return correct / max(total, 1), confidence / max(total, 1)


def infinite(loader_):
    while True:
        for batch in loader_:
            yield batch


def adapt(model, architecture, target_loader, replay_iter, action, device, lr, threshold, lambda_src, lambda_l2, anchor):
    steps = action_steps(action)
    params = configure_adaptation(model, architecture, action)
    if not params:
        return 0.0
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model.train(); running = 0.0; used = 0
    iterator = infinite(target_loader)
    for _ in range(steps):
        batch = next(iterator); labels = batch.pop("labels")  # labels are never used for target adaptation
        logits = model(**{k: v.to(device) for k, v in batch.items()})
        probs = logits.softmax(dim=1); conf, pseudo = probs.max(dim=1); keep = conf >= threshold
        loss_target = F.cross_entropy(logits[keep], pseudo[keep]) if keep.any() else logits.sum() * 0.0
        replay = next(replay_iter); replay_y = replay.pop("labels").to(device)
        replay_logits = model(**{k: v.to(device) for k, v in replay.items()})
        loss_source = F.cross_entropy(replay_logits, replay_y)
        loss_anchor = sum((p - anchor[n]).pow(2).mean() for n, p in model.named_parameters() if p.requires_grad)
        loss = loss_target + lambda_src * loss_source + lambda_l2 * loss_anchor
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        running += float(loss.detach()); used += 1
    return running / max(used, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", required=True, choices=["textcnn", "charcnn", "bilstm", "bigru", "bert", "roberta"])
    parser.add_argument("--source-only", action="store_true", help="Evaluate the stream with a frozen source model.")
    args = parser.parse_args(); arch = validate_architecture(args.architecture)
    seed = int(os.getenv("DA_SEED", "1")); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_note = torch.cuda.get_device_name(torch.cuda.current_device()) if device.type == "cuda" else "CPU"
    print(f"[{arch}] device={device} ({device_note})")
    ckpt_path = Path(os.getenv("DA_SOURCE_CKPT", str(Path("checkpoints/generalization/architectures") / f"source_{arch}_agnews.pt")))
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No source checkpoint: {ckpt_path}. Run the pretrain_source module first.")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    vocab = None if checkpoint["vocab"] is None else Vocabulary.from_state(checkpoint["vocab"])
    saved_backbone = checkpoint.get("backbone")
    backbone = saved_backbone if saved_backbone and Path(saved_backbone).is_dir() else resolve_backbone(arch)
    tokenizer = make_tokenizer(arch, backbone) if is_transformer(arch) else None
    model = build_model(arch, vocab, backbone).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    anchor = {n: p.detach().clone() for n, p in model.named_parameters()}
    train, test = load_ag_news(os.getenv("DA_AGNEWS_CACHE", "data/raw/generalization/ag_news"))
    cycles = int(os.getenv("DA_NUM_CYCLES", "5")); windows = int(os.getenv("DA_WINDOWS_PER_DOMAIN", "2"))
    batch_size = int(os.getenv("DA_BATCH_SIZE", "32")); workers = int(os.getenv("DA_NUM_WORKERS", "2"))
    train_n = int(os.getenv("DA_TRAIN_SAMPLES_PER_WINDOW", "512")); eval_n = int(os.getenv("DA_EVAL_SAMPLES_PER_WINDOW", "512"))
    replay_n = int(os.getenv("DA_SOURCE_REPLAY_SAMPLES", "2048")); replay_bs = int(os.getenv("DA_SOURCE_REPLAY_BATCH", str(batch_size)))
    lr = float(os.getenv("DA_LR", "2e-5" if is_transformer(arch) else "5e-4"))
    threshold = float(os.getenv("DA_PSEUDO_THRESH", "0.80")); lambda_src = float(os.getenv("DA_LAMBDA_SRC", "0.7")); lambda_l2 = float(os.getenv("DA_LAMBDA_L2", "1e-4"))
    guard_drop = float(os.getenv("DA_CLEAR_GUARD_MAX_DROP", "0.02"))
    default_tag = f"{arch}-source-only" if args.source_only else f"{arch}-legacy-adapter"
    tag = os.getenv("DA_TAG", default_tag)
    result_dir = Path(os.getenv("DA_RESULT_ROOT", "results/generalization/architectures")) / tag; result_dir.mkdir(parents=True, exist_ok=True)
    replay_loader = loader(train, "clean", tokenizer, vocab, replay_n, replay_bs, workers, seed + 17, shuffle=True)
    replay_iter = infinite(replay_loader)
    clear_guard = loader(test, "clean", tokenizer, vocab, int(os.getenv("DA_CLEAR_GUARD_SAMPLES", str(max(eval_n, 512)))), batch_size, workers, seed + 31)
    severity = {"clean": 0.08, "word_mask": 0.36, "token_drop": 0.56, "headline": 0.70}
    stream = [domain for _ in range(cycles) for domain in DOMAINS for _ in range(windows)]
    rows = []; previous_after = None
    for round_id, domain in enumerate(stream):
        target_train = loader(train, domain, tokenizer, vocab, train_n, batch_size, workers, seed + 1000 + round_id, shuffle=True)
        target_eval = loader(test, domain, tokenizer, vocab, eval_n, batch_size, workers, seed + 2000 + round_id)
        before, confidence = accuracy_and_confidence(model, target_eval, device)
        clear_before, _ = accuracy_and_confidence(model, clear_guard, device)
        drift_signal = severity[domain] + 0.75 * (1.0 - confidence)
        action = "A0" if args.source_only else action_for_risk(drift_signal)
        state = deepcopy(model.state_dict()); started = time.time()
        loss = adapt(model, arch, target_train, replay_iter, action, device, lr, threshold, lambda_src, lambda_l2, anchor) if not args.source_only else 0.0
        after, _ = accuracy_and_confidence(model, target_eval, device)
        clear_after, _ = accuracy_and_confidence(model, clear_guard, device)
        rollback = int(clear_after < clear_before - guard_drop)
        if rollback:
            model.load_state_dict(state); after, _ = accuracy_and_confidence(model, target_eval, device); clear_after, _ = accuracy_and_confidence(model, clear_guard, device)
        row = {"round": round_id, "target_domain": domain, "action": action, "action_steps": action_steps(action),
               "severity": severity[domain], "mean_confidence": confidence, "risk_score": drift_signal,
               "before_acc": before, "after_acc": after, "delta_acc": after - before,
               "clear_before_acc": clear_before, "clear_after_acc": clear_after, "rollback": rollback,
               "adapt_loss": loss, "retraining_time_s": time.time() - started}
        rows.append(row); previous_after = after
        print(f"[{arch} round={round_id:02d}] {domain:<10} action={action} acc={before:.4f}->{after:.4f}{' rollback' if rollback else ''}")
    with (result_dir / "round_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {"architecture": arch, "source_checkpoint": str(ckpt_path), "source_only": args.source_only,
               "rounds": len(rows), "avg_before_acc": float(np.mean([r["before_acc"] for r in rows])),
               "avg_after_acc": float(np.mean([r["after_acc"] for r in rows])), "result_dir": str(result_dir)}
    (result_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
