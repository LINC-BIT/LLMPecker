from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.multimodal.crisismmd import (
    DEFAULT_SOURCE_EVENTS,
    DEFAULT_TARGET_EVENTS,
    MODEL_ROOT_DEFAULT,
    SOURCE_CKPT_DEFAULT,
    SPLIT_ROOT_DEFAULT,
    collect_window_statistics,
    evaluate_metrics,
    freeze_for_blocks,
    iter_infinite,
    load_crisismmd_rows,
    load_source_checkpoint,
    load_vilt_processor,
    make_dataloader,
    parse_events,
    sample_rows,
    select_blocks_by_budget,
    set_seed,
    split_rows_for_offline_online,
    supervised_step,
)
from applications.multimodal.controller import ACTION_SPACE
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
set_seed(1)
torch.set_num_threads(4)


def _action_steps(name: str) -> int:
    return {
        "A0": int(os.environ.get("CL_A0_STEPS", str(ACTION_SPACE["A0"].num_iters))),
        "A1": int(os.environ.get("CL_A1_STEPS", str(ACTION_SPACE["A1"].num_iters))),
        "A2": int(os.environ.get("CL_A2_STEPS", str(ACTION_SPACE["A2"].num_iters))),
        "A3": int(os.environ.get("CL_A3_STEPS", str(ACTION_SPACE["A3"].num_iters))),
    }[name]


def _select_action(robust_risk: float, drift_slope: float, recent_fail_rate: float):
    low = float(os.environ.get("CL_ACTION_LOW_RISK", "0.75"))
    high = float(os.environ.get("CL_ACTION_HIGH_RISK", "1.70"))
    if robust_risk <= low:
        return ACTION_SPACE["A0"]
    if robust_risk >= high or recent_fail_rate > 0.25:
        return ACTION_SPACE["A3"]
    if robust_risk >= (low + high) / 2.0 or drift_slope > 0.05:
        return ACTION_SPACE["A2"]
    return ACTION_SPACE["A1"]


def _risk_from_stats(stats: Dict[str, float], drift_slope: float, recent_fail_rate: float) -> tuple[float, float, float, float]:
    beta_unc = float(os.environ.get("CL_BETA_UNCERTAINTY", "0.85"))
    lambda_shift = float(os.environ.get("CL_LAMBDA_SHIFT", "0.35"))
    tau_delta = float(os.environ.get("CL_TAU_DELTA", "0.12"))
    mu = float(
        0.55 * stats.get("severity", 0.0)
        + 0.20 * max(drift_slope, 0.0)
        + 0.25 * recent_fail_rate
    )
    unc = float(stats.get("uncertainty", 0.0))
    risk = float(max(0.0, (mu + beta_unc * unc) / max(tau_delta, 1e-6)))
    robust = float(risk + lambda_shift * stats.get("label_shift", 0.0) + lambda_shift * stats.get("pred_shift", 0.0))
    return mu, unc, risk, robust


def _adapt_supervised(
    model,
    train_loader,
    source_iter,
    eval_loader,
    source_guard_loader,
    device,
    block_indices: Sequence[int],
    action_name: str,
    num_steps: int,
    lr: float,
    lambda_src: float,
    anchor_params: Dict[str, torch.Tensor],
    lambda_l2: float,
    iter_eval_every: int,
    round_id: int,
    domain_name: str,
    robust_risk: float,
    iteration_history: List[Dict],
):
    if action_name == "A0" or num_steps <= 0 or not block_indices:
        return
    freeze_for_blocks(model, block_indices, train_classifier=True)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    step = 0
    while step < num_steps:
        for batch in train_loader:
            model.train()
            loss_t = supervised_step(model, batch, device)
            loss_src = torch.zeros((), device=device)
            if source_iter is not None and lambda_src > 0.0:
                loss_src = supervised_step(model, next(source_iter), device)
            loss_l2 = torch.zeros((), device=device)
            if lambda_l2 > 0.0:
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        loss_l2 = loss_l2 + (p - anchor_params[name].to(device)).pow(2).mean()
            loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % max(iter_eval_every, 1) == 0 or step == num_steps:
                iter_metrics = evaluate_metrics(model, eval_loader, device)
                guard_metrics = evaluate_metrics(model, source_guard_loader, device)
                iteration_history.append(
                    {
                        "round": int(round_id),
                        "target_domain": domain_name,
                        "action": action_name,
                        "adapt_iter": int(step),
                        "robust_risk": float(robust_risk),
                        "loss_total": float(loss.detach().item()),
                        "loss_t": float(loss_t.detach().item()),
                        "loss_src": float(loss_src.detach().item()),
                        "loss_l2": float(loss_l2.detach().item()),
                        "iter_after_acc": float(iter_metrics["acc"]),
                        "iter_after_macro_f1": float(iter_metrics["macro_f1"]),
                        "iter_source_guard_acc": float(guard_metrics["acc"]),
                        "rollback": 0,
                    }
                )
            if step >= num_steps:
                break


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_idx = int(os.environ.get("CL_GPU_IDX", os.environ.get("DA_GPU_IDX", "0")))
    out_tag = os.environ.get("CL_TAG", "final-crisismmd-cl")
    split_root = os.environ.get("CL_CRISIS_SPLIT_ROOT", SPLIT_ROOT_DEFAULT)
    model_root = os.environ.get("CL_VILT_MODEL_ROOT", MODEL_ROOT_DEFAULT)
    source_ckpt = os.environ.get("CL_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)
    source_events = parse_events(os.environ.get("CL_SOURCE_EVENTS"), DEFAULT_SOURCE_EVENTS)
    target_events = parse_events(os.environ.get("CL_TARGET_EVENTS"), DEFAULT_TARGET_EVENTS)
    num_cycles = int(os.environ.get("CL_NUM_CYCLES", "5"))
    windows_per_domain = int(os.environ.get("CL_WINDOWS_PER_DOMAIN", "2"))
    batch_size = int(os.environ.get("CL_BATCH_SIZE", "16"))
    workers = int(os.environ.get("CL_NUM_WORKERS", "4"))
    train_samples = int(os.environ.get("CL_TRAIN_SAMPLES_PER_WINDOW", "512"))
    eval_samples = int(os.environ.get("CL_EVAL_SAMPLES_PER_WINDOW", "256"))
    lr = float(os.environ.get("CL_LR", "1e-5"))
    lambda_src = float(os.environ.get("CL_LAMBDA_SRC", "0.35"))
    lambda_l2 = float(os.environ.get("CL_LAMBDA_L2", "1e-4"))
    source_replay_samples = int(os.environ.get("CL_SOURCE_REPLAY_SAMPLES", "512"))
    source_replay_batch = int(os.environ.get("CL_SOURCE_REPLAY_BATCH", "16"))
    iter_eval_every = int(os.environ.get("CL_ITER_EVAL_EVERY", "4"))
    source_guard_samples = int(os.environ.get("CL_SOURCE_GUARD_SAMPLES", str(max(256, eval_samples))))
    source_guard_max_drop = float(os.environ.get("CL_SOURCE_GUARD_MAX_DROP", "0.04"))
    risk_probe_batches = int(os.environ.get("CL_RISK_PROBE_BATCHES", "4"))
    offline_ratio = float(os.environ.get("CL_OFFLINE_CALIB_RATIO", "0.25"))
    split_seed = int(os.environ.get("CL_OFFLINE_SPLIT_SEED", "11"))

    processor = load_vilt_processor(model_root)
    model = load_source_checkpoint(source_ckpt, device, model_root=model_root)
    anchor_params = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)

    source_train_rows = load_crisismmd_rows(split_root, ["train"], source_events)
    source_dev_rows = load_crisismmd_rows(split_root, ["dev"], source_events)
    source_guard_rows = sample_rows(source_dev_rows, source_guard_samples, 42)
    source_guard_loader = make_dataloader(source_guard_rows, batch_size, workers, False, processor)
    source_replay_rows = sample_rows(source_train_rows, source_replay_samples, 2027)
    source_replay_loader = make_dataloader(source_replay_rows, source_replay_batch, workers, True, processor)
    source_iter = iter_infinite(source_replay_loader) if lambda_src > 0.0 else None

    online_domain_rows = {}
    for event in target_events:
        rows = load_crisismmd_rows(split_root, ["train", "dev", "test"], [event])
        _, online_rows = split_rows_for_offline_online(rows, offline_ratio, split_seed)
        online_domain_rows[event] = online_rows

    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    prev_severity = 0.0
    rolling_fail = 0.0
    prev_action = "A0"
    prev_delta_f1 = 0.0

    stream_events = [e for _ in range(num_cycles) for e in target_events for _w in range(windows_per_domain)]
    for rid, event in enumerate(stream_events):
        domain_name = f"CrisisMMD-{event}"
        base_rows = online_domain_rows[event]
        train_rows = sample_rows(base_rows, train_samples, 1000 + rid)
        eval_rows = sample_rows(base_rows, eval_samples, 2000 + rid)
        train_loader = make_dataloader(train_rows, batch_size, workers, True, processor)
        eval_loader = make_dataloader(eval_rows, batch_size, workers, False, processor)

        before = evaluate_metrics(model, eval_loader, device)
        guard_before = evaluate_metrics(model, source_guard_loader, device)
        stats = collect_window_statistics(model, train_loader, device, train_rows, risk_probe_batches)
        severity = float(stats.get("severity", 0.0))
        drift_slope = severity - prev_severity
        mu, unc, risk, robust_risk = _risk_from_stats(stats, drift_slope, rolling_fail)
        action = _select_action(robust_risk, drift_slope, rolling_fail)
        if prev_action == "A3" and prev_delta_f1 < -0.01 and action.name == "A3":
            action = ACTION_SPACE["A2"]
        steps = _action_steps(action.name)
        selected_blocks = select_blocks_by_budget(robust_risk, action.block_budget)

        pre_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        iteration_history.append(
            {
                "round": int(rid),
                "target_domain": domain_name,
                "action": action.name,
                "adapt_iter": 0,
                "robust_risk": float(robust_risk),
                "iter_after_acc": float(before["acc"]),
                "iter_after_macro_f1": float(before["macro_f1"]),
                "iter_source_guard_acc": float(guard_before["acc"]),
                "rollback": 0,
            }
        )

        t0 = time.time()
        monitor.start()
        _adapt_supervised(
            model,
            train_loader,
            source_iter,
            eval_loader,
            source_guard_loader,
            device,
            selected_blocks,
            action.name,
            steps,
            lr,
            lambda_src,
            anchor_params,
            lambda_l2,
            iter_eval_every,
            rid,
            domain_name,
            robust_risk,
            iteration_history,
        )
        after = evaluate_metrics(model, eval_loader, device)
        guard_after = evaluate_metrics(model, source_guard_loader, device)
        rollback = 0
        if guard_after["acc"] < guard_before["acc"] - source_guard_max_drop:
            model.load_state_dict(pre_state, strict=False)
            after = evaluate_metrics(model, eval_loader, device)
            guard_after = evaluate_metrics(model, source_guard_loader, device)
            rollback = 1
            iteration_history.append(
                {
                    "round": int(rid),
                    "target_domain": domain_name,
                    "action": action.name,
                    "adapt_iter": -1,
                    "robust_risk": float(robust_risk),
                    "iter_after_acc": float(after["acc"]),
                    "iter_after_macro_f1": float(after["macro_f1"]),
                    "iter_source_guard_acc": float(guard_after["acc"]),
                    "rollback": 1,
                }
            )
        monitor.stop()
        elapsed = time.time() - t0

        delta_acc = float(after["acc"] - before["acc"])
        delta_f1 = float(after["macro_f1"] - before["macro_f1"])
        rolling_fail = 0.7 * rolling_fail + 0.3 * float(max(0.0, 1.0 - after["macro_f1"]))
        prev_severity = severity
        prev_action = action.name
        prev_delta_f1 = delta_f1

        row = {
            "round": rid,
            "target_domain": domain_name,
            "event_name": event,
            "action": action.name,
            "action_steps": steps,
            "severity": float(severity),
            "risk_mean": float(mu),
            "uncertainty": float(unc),
            "risk_score": float(risk),
            "robust_risk": float(robust_risk),
            "selected_blocks": ",".join(str(x) for x in selected_blocks),
            "selected_block_count": int(len(selected_blocks)),
            "mean_conf": float(stats.get("mean_conf", 0.0)),
            "mean_entropy": float(stats.get("mean_entropy", 0.0)),
            "label_shift": float(stats.get("label_shift", 0.0)),
            "pred_shift": float(stats.get("pred_shift", 0.0)),
            "before_acc": float(before["acc"]),
            "after_acc": float(after["acc"]),
            "delta_acc": delta_acc,
            "before_macro_f1": float(before["macro_f1"]),
            "after_macro_f1": float(after["macro_f1"]),
            "delta_macro_f1": delta_f1,
            "source_guard_before_acc": float(guard_before["acc"]),
            "source_guard_after_acc": float(guard_after["acc"]),
            "rollback": rollback,
            "retraining_time_s": float(elapsed),
            **monitor.summarize(),
        }
        history.append(row)
        write_json(os.path.join(log_dir, "round_metrics.json"), history, backup=False)
        write_json(os.path.join(log_dir, "iteration_metrics.json"), iteration_history, backup=False)
        logger.info(
            f"[round={rid}] {domain_name} action={action.name} blocks={selected_blocks} "
            f"acc={before['acc']:.4f}->{after['acc']:.4f} f1={before['macro_f1']:.4f}->{after['macro_f1']:.4f}"
        )

    with open(os.path.join(log_dir, "round_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    iter_fields = sorted({k for r in iteration_history for k in r.keys()})
    with open(os.path.join(log_dir, "iteration_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=iter_fields)
        writer.writeheader()
        writer.writerows(iteration_history)

    summary = {
        "num_rounds": len(history),
        "num_cycles": num_cycles,
        "windows_per_domain": windows_per_domain,
        "source_events": source_events,
        "target_events": target_events,
        "avg_before_acc": float(sum(h["before_acc"] for h in history) / max(len(history), 1)),
        "avg_after_acc": float(sum(h["after_acc"] for h in history) / max(len(history), 1)),
        "avg_delta_acc": float(sum(h["delta_acc"] for h in history) / max(len(history), 1)),
        "avg_before_macro_f1": float(sum(h["before_macro_f1"] for h in history) / max(len(history), 1)),
        "avg_after_macro_f1": float(sum(h["after_macro_f1"] for h in history) / max(len(history), 1)),
        "avg_delta_macro_f1": float(sum(h["delta_macro_f1"] for h in history) / max(len(history), 1)),
        "avg_selected_block_count": float(sum(h["selected_block_count"] for h in history) / max(len(history), 1)),
        "total_energy_j": float(sum(h.get("energy_j", 0.0) for h in history)),
        "avg_gpu_mem_mb": float(sum(h.get("avg_gpu_mem_mb", 0.0) for h in history) / max(len(history), 1)),
        "num_iteration_records": len(iteration_history),
        "iter_eval_every": iter_eval_every,
    }
    Path(os.path.join(log_dir, "summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Experiment done.")
    print(f"log_dir={log_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
