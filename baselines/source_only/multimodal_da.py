from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.multimodal.driver_attention import (
    DATA_ROOT_DEFAULT,
    DOMAINS,
    MODEL_ROOT_DEFAULT,
    SOURCE_CKPT_DEFAULT,
    SOURCE_VAL_FILE,
    collate_multimodal,
    evaluate_accuracy,
    load_jsonl_dataset,
    load_source_checkpoint,
    load_vilt_processor,
    sample_subset,
    set_seed,
)
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
set_seed(1)
torch.set_num_threads(4)


def _make_loader(data_root: str, filename: str, sample_n: int, batch_size: int, workers: int, seed: int, processor):
    ds = load_jsonl_dataset(data_root, filename)
    if sample_n > 0:
        ds = sample_subset(ds, sample_n, seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        collate_fn=lambda batch: collate_multimodal(batch, processor),
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_idx = int(os.environ.get("DA_GPU_IDX", "0"))
    out_tag = os.environ.get("DA_TAG", "source-only-mm-da")
    data_root = os.environ.get("DA_BDDA_ROOT", DATA_ROOT_DEFAULT)
    model_root = os.environ.get("DA_VILT_MODEL_ROOT", MODEL_ROOT_DEFAULT)
    source_ckpt = os.environ.get("DA_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)
    num_cycles = int(os.environ.get("DA_NUM_CYCLES", "5"))
    windows_per_domain = int(os.environ.get("DA_WINDOWS_PER_DOMAIN", "2"))
    batch_size = int(os.environ.get("DA_BATCH_SIZE", "16"))
    workers = int(os.environ.get("DA_NUM_WORKERS", "4"))
    eval_samples = int(os.environ.get("DA_EVAL_SAMPLES_PER_WINDOW", "512"))
    clear_guard_samples = int(os.environ.get("DA_CLEAR_GUARD_SAMPLES", str(max(512, eval_samples))))

    processor = load_vilt_processor(model_root)
    model = load_source_checkpoint(source_ckpt, device, model_root=model_root)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)

    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    clear_guard_loader = _make_loader(data_root, SOURCE_VAL_FILE, clear_guard_samples, batch_size, workers, 42, processor)

    stream_domains = [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]
    for rid, domain in enumerate(stream_domains):
        domain_name = f"BDD-A-{domain}"
        eval_loader = _make_loader(data_root, f"{domain}.jsonl", eval_samples, batch_size, workers, 1000 + rid, processor)

        t0 = time.time()
        monitor.start()
        acc = evaluate_accuracy(model, eval_loader, device)
        clear_acc = evaluate_accuracy(model, clear_guard_loader, device)
        monitor.stop()
        elapsed = time.time() - t0

        iteration_history.append(
            {
                "round": int(rid),
                "target_domain": domain_name,
                "action": "Source-Only",
                "adapt_iter": 0,
                "robust_risk": 0.0,
                "loss_total": 0.0,
                "loss_t": 0.0,
                "loss_src": 0.0,
                "loss_l2": 0.0,
                "iter_after_acc": float(acc),
                "iter_clear_after_acc": float(clear_acc),
                "rollback": 0,
            }
        )
        row = {
            "round": rid,
            "target_domain": domain_name,
            "action": "Source-Only",
            "action_steps": 0,
            "severity": 0.0,
            "risk_mean": 0.0,
            "uncertainty": 0.0,
            "risk_score": 0.0,
            "novelty": 0.0,
            "robust_risk": 0.0,
            "before_acc": float(acc),
            "after_acc": float(acc),
            "delta_acc": 0.0,
            "clear_before_acc": float(clear_acc),
            "clear_after_acc": float(clear_acc),
            "rollback": 0,
            "retraining_time_s": float(elapsed),
            **monitor.summarize(),
        }
        history.append(row)
        write_json(os.path.join(log_dir, "round_metrics.json"), history, backup=False)
        write_json(os.path.join(log_dir, "iteration_metrics.json"), iteration_history, backup=False)
        logger.info(f"[round={rid}] {domain_name} action=Source-Only acc={acc:.4f}")

    with open(os.path.join(log_dir, "round_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    with open(os.path.join(log_dir, "iteration_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys()))
        writer.writeheader()
        writer.writerows(iteration_history)

    summary = {
        "num_rounds": len(history),
        "num_cycles": num_cycles,
        "windows_per_domain": windows_per_domain,
        "avg_before_acc": float(sum(h["before_acc"] for h in history) / max(len(history), 1)),
        "avg_after_acc": float(sum(h["after_acc"] for h in history) / max(len(history), 1)),
        "avg_delta_acc": 0.0,
        "total_energy_j": float(sum(h["energy_j"] for h in history)),
        "avg_gpu_mem_mb": float(sum(h["avg_gpu_mem_mb"] for h in history) / max(len(history), 1)),
        "num_iteration_records": len(iteration_history),
        "iter_eval_every": 0,
    }
    Path(os.path.join(log_dir, "summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Experiment done.")
    print(f"log_dir={log_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
