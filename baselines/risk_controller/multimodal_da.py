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

from applications.multimodal.controller import ACTION_SPACE, DEFAULT_POLICY_PATH, DriftRiskController
from applications.multimodal.driver_attention import (
    DATA_ROOT_DEFAULT,
    DOMAINS,
    MODEL_ROOT_DEFAULT,
    SOURCE_CKPT_DEFAULT,
    SOURCE_TRAIN_FILE,
    SOURCE_VAL_FILE,
    collect_window_statistics,
    evaluate_accuracy,
    freeze_for_blocks,
    iter_infinite,
    load_jsonl,
    load_source_checkpoint,
    load_vilt_processor,
    make_dataloader,
    pseudo_label_step,
    sample_rows,
    set_seed,
    split_rows_for_offline_online,
    supervised_step,
)
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
set_seed(1)
torch.set_num_threads(4)


def _action_steps(name: str) -> int:
    return {
        "A0": int(os.environ.get("DA_A0_STEPS", str(ACTION_SPACE["A0"].num_iters))),
        "A1": int(os.environ.get("DA_A1_STEPS", str(ACTION_SPACE["A1"].num_iters))),
        "A2": int(os.environ.get("DA_A2_STEPS", str(ACTION_SPACE["A2"].num_iters))),
        "A3": int(os.environ.get("DA_A3_STEPS", str(ACTION_SPACE["A3"].num_iters))),
    }[name]


def _adapt(
    model,
    train_loader,
    source_iter,
    eval_loader,
    clear_guard_loader,
    device,
    block_indices: Sequence[int],
    action_name: str,
    num_steps: int,
    lr: float,
    lambda_src: float,
    anchor_params: Dict[str, torch.Tensor],
    lambda_l2: float,
    pseudo_thresh: float,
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
            loss_t, _ = pseudo_label_step(model, batch, device, pseudo_thresh)
            loss_src = torch.zeros((), device=device)
            if source_iter is not None and lambda_src > 0.0:
                src_batch = next(source_iter)
                loss_src = supervised_step(model, src_batch, device)
            loss_l2 = torch.zeros((), device=device)
            if lambda_l2 > 0.0:
                for name, p_cur in model.named_parameters():
                    if p_cur.requires_grad:
                        loss_l2 = loss_l2 + (p_cur - anchor_params[name].to(device)).pow(2).mean()
            loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % max(iter_eval_every, 1) == 0 or step == num_steps:
                iter_after_acc = evaluate_accuracy(model, eval_loader, device)
                iter_clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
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
                        "iter_after_acc": float(iter_after_acc),
                        "iter_clear_after_acc": float(iter_clear_after_acc),
                        "rollback": 0,
                    }
                )
            if step >= num_steps:
                break


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_idx = int(os.environ.get("DA_GPU_IDX", "0"))
    out_tag = os.environ.get("DA_TAG", "final-mm-da")
    data_root = os.environ.get("DA_BDDA_ROOT", DATA_ROOT_DEFAULT)
    model_root = os.environ.get("DA_VILT_MODEL_ROOT", MODEL_ROOT_DEFAULT)
    source_ckpt = os.environ.get("DA_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)
    policy_path = Path(os.environ.get("DA_OFFLINE_POLICY_PATH", str(DEFAULT_POLICY_PATH)))
    num_cycles = int(os.environ.get("DA_NUM_CYCLES", "5"))
    windows_per_domain = int(os.environ.get("DA_WINDOWS_PER_DOMAIN", "2"))
    batch_size = int(os.environ.get("DA_BATCH_SIZE", "16"))
    workers = int(os.environ.get("DA_NUM_WORKERS", "4"))
    train_samples = int(os.environ.get("DA_TRAIN_SAMPLES_PER_WINDOW", "1024"))
    eval_samples = int(os.environ.get("DA_EVAL_SAMPLES_PER_WINDOW", "512"))
    lr = float(os.environ.get("DA_LR", "1e-5"))
    pseudo_thresh = float(os.environ.get("DA_PSEUDO_THRESH", "0.70"))
    lambda_src = float(os.environ.get("DA_LAMBDA_SRC", "0.5"))
    lambda_l2 = float(os.environ.get("DA_LAMBDA_L2", "1e-4"))
    use_source_replay = os.environ.get("DA_USE_SOURCE_REPLAY", "1") == "1"
    source_replay_samples = int(os.environ.get("DA_SOURCE_REPLAY_SAMPLES", "1024"))
    source_replay_batch = int(os.environ.get("DA_SOURCE_REPLAY_BATCH", "16"))
    iter_eval_every = int(os.environ.get("DA_ITER_EVAL_EVERY", "4"))
    clear_guard_samples = int(os.environ.get("DA_CLEAR_GUARD_SAMPLES", str(max(512, eval_samples))))
    clear_guard_max_drop = float(os.environ.get("DA_CLEAR_GUARD_MAX_DROP", "0.02"))
    risk_probe_batches = int(os.environ.get("DA_RISK_PROBE_BATCHES", "4"))
    offline_ratio = float(os.environ.get("DA_OFFLINE_CALIB_RATIO", "0.25"))
    split_seed = int(os.environ.get("DA_OFFLINE_SPLIT_SEED", "11"))

    processor = load_vilt_processor(model_root)
    model = load_source_checkpoint(source_ckpt, device, model_root=model_root)
    anchor_params = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    controller = DriftRiskController(policy_path=policy_path)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)

    clear_rows = load_jsonl(os.path.join(data_root, SOURCE_VAL_FILE))
    clear_rows = sample_rows(clear_rows, clear_guard_samples, 42)
    clear_guard_loader = make_dataloader(clear_rows, batch_size, workers, False, processor)

    source_iter = None
    if use_source_replay:
        src_rows = load_jsonl(os.path.join(data_root, SOURCE_TRAIN_FILE))
        src_rows = sample_rows(src_rows, source_replay_samples, 2027)
        src_loader = make_dataloader(src_rows, source_replay_batch, workers, True, processor)
        source_iter = iter_infinite(src_loader)

    online_domain_rows = {}
    for domain in DOMAINS:
        rows = load_jsonl(os.path.join(data_root, f"{domain}.jsonl"))
        _, online_rows = split_rows_for_offline_online(rows, offline_ratio, split_seed)
        online_domain_rows[domain] = online_rows

    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    prev_severity = 0.0
    rolling_fail = 0.0
    prev_action = "A0"
    prev_delta_acc = 0.0

    stream_domains = [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]
    for rid, domain in enumerate(stream_domains):
        domain_name = f"BDD-A-{domain}"
        base_rows = online_domain_rows[domain]
        train_rows = sample_rows(base_rows, train_samples, 1000 + rid)
        eval_rows = sample_rows(base_rows, eval_samples, 2000 + rid)
        train_loader = make_dataloader(train_rows, batch_size, workers, True, processor)
        eval_loader = make_dataloader(eval_rows, batch_size, workers, False, processor)

        before_acc = evaluate_accuracy(model, eval_loader, device)
        clear_before_acc = evaluate_accuracy(model, clear_guard_loader, device)
        stats = collect_window_statistics(model, train_loader, device, train_rows, risk_probe_batches)
        severity = controller.estimate_severity(stats)
        drift_slope = severity - prev_severity
        mu, unc, risk = controller.predict_risk(stats, drift_slope, rolling_fail)
        novelty = controller.estimate_novelty(domain_name, stats)
        robust_risk = controller.robust_risk(risk, novelty)
        action = controller.select_action(stats, robust_risk, drift_slope, rolling_fail)
        if prev_action == "A3" and prev_delta_acc < -0.01 and action.name == "A3":
            action = ACTION_SPACE["A2"]
        steps = _action_steps(action.name)
        selected_blocks = controller.select_blocks(domain_name, robust_risk, action.block_budget)

        pre_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        iteration_history.append(
            {
                "round": int(rid),
                "target_domain": domain_name,
                "action": action.name,
                "adapt_iter": 0,
                "robust_risk": float(robust_risk),
                "loss_total": 0.0,
                "loss_t": 0.0,
                "loss_src": 0.0,
                "loss_l2": 0.0,
                "iter_after_acc": float(before_acc),
                "iter_clear_after_acc": float(clear_before_acc),
                "rollback": 0,
            }
        )

        t0 = time.time()
        monitor.start()
        _adapt(
            model,
            train_loader,
            source_iter,
            eval_loader,
            clear_guard_loader,
            device,
            selected_blocks,
            action.name,
            steps,
            lr,
            lambda_src,
            anchor_params,
            lambda_l2,
            pseudo_thresh,
            iter_eval_every,
            rid,
            domain_name,
            robust_risk,
            iteration_history,
        )
        after_acc = evaluate_accuracy(model, eval_loader, device)
        clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
        rollback = 0
        if clear_after_acc < clear_before_acc - clear_guard_max_drop:
            model.load_state_dict(pre_state, strict=False)
            after_acc = evaluate_accuracy(model, eval_loader, device)
            clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
            rollback = 1
            iteration_history.append(
                {
                    "round": int(rid),
                    "target_domain": domain_name,
                    "action": action.name,
                    "adapt_iter": -1,
                    "robust_risk": float(robust_risk),
                    "loss_total": 0.0,
                    "loss_t": 0.0,
                    "loss_src": 0.0,
                    "loss_l2": 0.0,
                    "iter_after_acc": float(after_acc),
                    "iter_clear_after_acc": float(clear_after_acc),
                    "rollback": 1,
                }
            )
        monitor.stop()
        elapsed = time.time() - t0

        delta_acc = float(after_acc - before_acc)
        rolling_fail = 0.7 * rolling_fail + 0.3 * float(max(0.0, clear_before_acc - after_acc))
        prev_severity = severity
        prev_action = action.name
        prev_delta_acc = delta_acc

        row = {
            "round": rid,
            "target_domain": domain_name,
            "action": action.name,
            "action_steps": steps,
            "severity": float(severity),
            "risk_mean": float(mu),
            "uncertainty": float(unc),
            "risk_score": float(risk),
            "novelty": float(novelty),
            "robust_risk": float(robust_risk),
            "selected_blocks": ",".join(str(x) for x in selected_blocks),
            "selected_block_count": int(len(selected_blocks)),
            "mean_conf": float(stats.get("mean_conf", 0.0)),
            "mean_entropy": float(stats.get("mean_entropy", 0.0)),
            "meta_risk": float(stats.get("meta_risk", 0.0)),
            "vehicle_density": float(stats.get("vehicle_density", 0.0)),
            "signal_density": float(stats.get("signal_density", 0.0)),
            "vru_density": float(stats.get("vru_density", 0.0)),
            "before_acc": float(before_acc),
            "after_acc": float(after_acc),
            "delta_acc": delta_acc,
            "clear_before_acc": float(clear_before_acc),
            "clear_after_acc": float(clear_after_acc),
            "rollback": rollback,
            "retraining_time_s": float(elapsed),
            **monitor.summarize(),
        }
        history.append(row)
        write_json(os.path.join(log_dir, "round_metrics.json"), history, backup=False)
        write_json(os.path.join(log_dir, "iteration_metrics.json"), iteration_history, backup=False)
        logger.info(f"[round={rid}] {domain_name} action={action.name} blocks={selected_blocks} acc={before_acc:.4f}->{after_acc:.4f}")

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
        "avg_before_acc": float(sum(h["before_acc"] for h in history) / max(len(history), 1)),
        "avg_after_acc": float(sum(h["after_acc"] for h in history) / max(len(history), 1)),
        "avg_delta_acc": float(sum(h["delta_acc"] for h in history) / max(len(history), 1)),
        "avg_selected_block_count": float(sum(h["selected_block_count"] for h in history) / max(len(history), 1)),
        "total_energy_j": float(sum(h["energy_j"] for h in history)),
        "avg_gpu_mem_mb": float(sum(h["avg_gpu_mem_mb"] for h in history) / max(len(history), 1)),
        "num_iteration_records": len(iteration_history),
        "iter_eval_every": iter_eval_every,
        "offline_policy_path": str(policy_path),
    }
    Path(os.path.join(log_dir, "summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Experiment done.")
    print(f"log_dir={log_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
