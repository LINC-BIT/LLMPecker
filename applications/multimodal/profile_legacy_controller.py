from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.multimodal.controller import ACTION_SPACE, ACTION_TO_ID, DEFAULT_POLICY_PATH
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
    set_seed,
    split_rows_for_offline_online,
    sample_rows,
    supervised_step,
)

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


def _feature_vector(stats: Dict[str, float], drift_slope: float, recent_fail_rate: float) -> List[float]:
    return [
        float(stats.get("severity", 0.0)),
        float(stats.get("uncertainty", 0.0)),
        float(stats.get("mean_conf", 0.0)),
        float(stats.get("mean_entropy", 0.0)),
        float(stats.get("mean_margin", 0.0)),
        float(stats.get("meta_risk", 0.0)),
        float(stats.get("vehicle_density", 0.0)),
        float(stats.get("signal_density", 0.0)),
        float(stats.get("vru_density", 0.0)),
        float(stats.get("heavy_vehicle_density", 0.0)),
        float(drift_slope),
        float(recent_fail_rate),
    ]


def _adapt(
    model,
    train_loader,
    source_iter,
    eval_loader,
    clear_guard_loader,
    device,
    block_indices: Sequence[int],
    num_steps: int,
    lr: float,
    lambda_src: float,
    anchor_params: Dict[str, torch.Tensor],
    lambda_l2: float,
    pseudo_thresh: float,
):
    if num_steps <= 0 or not block_indices:
        after_acc = evaluate_accuracy(model, eval_loader, device)
        clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
        return after_acc, clear_after_acc
    freeze_for_blocks(model, block_indices, train_classifier=True)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        after_acc = evaluate_accuracy(model, eval_loader, device)
        clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
        return after_acc, clear_after_acc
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
            if step >= num_steps:
                break
    after_acc = evaluate_accuracy(model, eval_loader, device)
    clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
    return after_acc, clear_after_acc


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = os.environ.get("DA_BDDA_ROOT", DATA_ROOT_DEFAULT)
    model_root = os.environ.get("DA_VILT_MODEL_ROOT", MODEL_ROOT_DEFAULT)
    source_ckpt = os.environ.get("DA_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)
    out_path = Path(os.environ.get("DA_OFFLINE_POLICY_PATH", str(DEFAULT_POLICY_PATH)))
    offline_ratio = float(os.environ.get("DA_OFFLINE_CALIB_RATIO", "0.25"))
    split_seed = int(os.environ.get("DA_OFFLINE_SPLIT_SEED", "11"))
    num_windows = int(os.environ.get("DA_OFFLINE_NUM_WINDOWS", "2"))
    batch_size = int(os.environ.get("DA_BATCH_SIZE", "16"))
    workers = int(os.environ.get("DA_NUM_WORKERS", "4"))
    train_samples = int(os.environ.get("DA_OFFLINE_TRAIN_SAMPLES", os.environ.get("DA_TRAIN_SAMPLES_PER_WINDOW", "512")))
    eval_samples = int(os.environ.get("DA_OFFLINE_EVAL_SAMPLES", os.environ.get("DA_EVAL_SAMPLES_PER_WINDOW", "256")))
    clear_guard_samples = int(os.environ.get("DA_CLEAR_GUARD_SAMPLES", str(max(256, eval_samples))))
    source_replay_samples = int(os.environ.get("DA_SOURCE_REPLAY_SAMPLES", "512"))
    source_replay_batch = int(os.environ.get("DA_SOURCE_REPLAY_BATCH", "16"))
    use_source_replay = os.environ.get("DA_USE_SOURCE_REPLAY", "1") == "1"
    lr = float(os.environ.get("DA_LR", "1e-5"))
    lambda_src = float(os.environ.get("DA_LAMBDA_SRC", "0.5"))
    lambda_l2 = float(os.environ.get("DA_LAMBDA_L2", "1e-4"))
    pseudo_thresh = float(os.environ.get("DA_PSEUDO_THRESH", "0.70"))
    risk_probe_batches = int(os.environ.get("DA_RISK_PROBE_BATCHES", "4"))
    block_probe_steps = int(os.environ.get("DA_OFFLINE_BLOCK_PROBE_STEPS", "4"))
    action_cost_lambda = float(os.environ.get("DA_OFFLINE_ACTION_COST_LAMBDA", "0.20"))
    forget_lambda = float(os.environ.get("DA_OFFLINE_FORGET_LAMBDA", "0.50"))

    processor = load_vilt_processor(model_root)
    clear_rows = load_jsonl(os.path.join(data_root, SOURCE_VAL_FILE))
    clear_rows = sample_rows(clear_rows, clear_guard_samples, 42)
    clear_guard_loader = make_dataloader(clear_rows, batch_size, workers, False, processor)

    source_iter = None
    if use_source_replay:
        src_rows = load_jsonl(os.path.join(data_root, SOURCE_TRAIN_FILE))
        src_rows = sample_rows(src_rows, source_replay_samples, 2027)
        src_loader = make_dataloader(src_rows, source_replay_batch, workers, True, processor)
        source_iter = iter_infinite(src_loader)

    risk_x_train: List[List[float]] = []
    risk_y_train: List[float] = []
    action_x_train: List[List[float]] = []
    action_y_train: List[int] = []
    domain_vectors: Dict[str, List[List[float]]] = defaultdict(list)
    block_gain_bank: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    block_clear_bank: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))

    prev_severity_by_domain = defaultdict(float)
    recent_fail_by_domain = defaultdict(float)

    for domain in DOMAINS:
        domain_name = f"BDD-A-{domain}"
        rows = load_jsonl(os.path.join(data_root, f"{domain}.jsonl"))
        offline_rows, _ = split_rows_for_offline_online(rows, offline_ratio, split_seed)
        for wid in range(num_windows):
            train_rows = sample_rows(offline_rows, train_samples, 1000 + wid)
            eval_rows = sample_rows(offline_rows, eval_samples, 2000 + wid)
            train_loader = make_dataloader(train_rows, batch_size, workers, True, processor)
            eval_loader = make_dataloader(eval_rows, batch_size, workers, False, processor)

            base_model = load_source_checkpoint(source_ckpt, device, model_root=model_root)
            before_acc = evaluate_accuracy(base_model, eval_loader, device)
            clear_before_acc = evaluate_accuracy(base_model, clear_guard_loader, device)
            stats = collect_window_statistics(base_model, train_loader, device, train_rows, risk_probe_batches)
            drift_slope = float(stats["severity"] - prev_severity_by_domain[domain_name])
            feat = _feature_vector(stats, drift_slope, recent_fail_by_domain[domain_name])
            risk_x_train.append(feat)
            risk_y_train.append(float(max(0.0, clear_before_acc - before_acc)))
            action_x_train.append(feat)
            domain_vectors[domain_name].append(feat[:8])

            block_scores = []
            num_blocks = len(base_model.backbone.vilt.encoder.layer)
            for blk_idx in range(num_blocks):
                sim_model = load_source_checkpoint(source_ckpt, device, model_root=model_root)
                anchor_params = {name: p.detach().cpu().clone() for name, p in sim_model.named_parameters()}
                after_acc, clear_after_acc = _adapt(
                    sim_model,
                    train_loader,
                    source_iter,
                    eval_loader,
                    clear_guard_loader,
                    device,
                    [blk_idx],
                    block_probe_steps,
                    lr,
                    lambda_src,
                    anchor_params,
                    lambda_l2,
                    pseudo_thresh,
                )
                clear_drop = max(0.0, clear_before_acc - clear_after_acc)
                block_gain = (after_acc - before_acc) - forget_lambda * clear_drop
                block_gain_bank[domain_name][blk_idx].append(float(block_gain))
                block_clear_bank[domain_name][blk_idx].append(float(clear_drop))
                block_scores.append((float(block_gain), blk_idx))

            block_scores.sort(reverse=True)
            ranked_blocks = [idx for _, idx in block_scores]
            action_utility = {}
            for action_name, cfg in ACTION_SPACE.items():
                if action_name == "A0":
                    after_acc = before_acc
                    clear_after_acc = clear_before_acc
                else:
                    sim_model = load_source_checkpoint(source_ckpt, device, model_root=model_root)
                    anchor_params = {name: p.detach().cpu().clone() for name, p in sim_model.named_parameters()}
                    selected = ranked_blocks[: cfg.block_budget]
                    after_acc, clear_after_acc = _adapt(
                        sim_model,
                        train_loader,
                        source_iter,
                        eval_loader,
                        clear_guard_loader,
                        device,
                        selected,
                        _action_steps(action_name),
                        lr,
                        lambda_src,
                        anchor_params,
                        lambda_l2,
                        pseudo_thresh,
                    )
                clear_drop = max(0.0, clear_before_acc - clear_after_acc)
                utility = (after_acc - before_acc) - action_cost_lambda * float(cfg.cost) - forget_lambda * clear_drop
                action_utility[action_name] = float(utility)
            best_action = max(action_utility.items(), key=lambda kv: kv[1])[0]
            action_y_train.append(ACTION_TO_ID[best_action])
            prev_severity_by_domain[domain_name] = float(stats["severity"])
            recent_fail_by_domain[domain_name] = 0.7 * recent_fail_by_domain[domain_name] + 0.3 * float(max(0.0, clear_before_acc - before_acc))
            logger.info(f"[offline] {domain_name} window={wid} before_acc={before_acc:.4f} best_action={best_action}")

    domain_centroids = {}
    for domain_name, vecs in domain_vectors.items():
        arr = np.array(vecs, dtype=np.float32)
        domain_centroids[domain_name] = {"vector": arr.mean(axis=0).tolist(), "count": int(arr.shape[0])}
    all_vecs = np.array([v for vecs in domain_vectors.values() for v in vecs], dtype=np.float32)
    domain_centroids["__global__"] = {"vector": all_vecs.mean(axis=0).tolist(), "count": int(all_vecs.shape[0])}

    block_profiles = {}
    global_profiles = []
    num_blocks = max(len(v) for v in block_gain_bank.values()) if block_gain_bank else 12
    for domain_name, block_map in block_gain_bank.items():
        cur = []
        for blk_idx in range(num_blocks):
            gains = block_map.get(blk_idx, [0.0])
            mean_gain = float(np.mean(gains))
            std_gain = float(np.std(gains))
            clear_drop = float(np.mean(block_clear_bank[domain_name].get(blk_idx, [0.0])))
            stability = float(1.0 / (1.0 + std_gain + clear_drop))
            cost = float(0.85 + 0.06 * blk_idx)
            cur.append({"idx": int(blk_idx), "gain": mean_gain, "cost": cost, "stability": stability, "count": len(gains)})
        block_profiles[domain_name] = cur
        global_profiles.extend(cur)
    if global_profiles:
        merged = defaultdict(list)
        for p in global_profiles:
            merged[int(p["idx"])] .append(p)
        block_profiles["__global__"] = [
            {
                "idx": idx,
                "gain": float(np.mean([x["gain"] for x in vals])),
                "cost": float(np.mean([x["cost"] for x in vals])),
                "stability": float(np.mean([x["stability"] for x in vals])),
                "count": int(sum(x["count"] for x in vals)),
            }
            for idx, vals in sorted(merged.items())
        ]

    resid = np.abs(np.array(risk_y_train, dtype=np.float32) - np.mean(np.array(risk_y_train, dtype=np.float32)))
    unique_actions = sorted(set(action_y_train))
    policy = {
        "risk_x_train": risk_x_train,
        "risk_y_train": risk_y_train,
        "action_x_train": action_x_train,
        "action_y_train": action_y_train,
        "single_action_name": None if len(unique_actions) > 1 else [k for k, v in ACTION_TO_ID.items() if v == unique_actions[0]][0],
        "domain_centroids": domain_centroids,
        "block_profiles": block_profiles,
        "known_domains": [f"BDD-A-{d}" for d in DOMAINS],
        "risk_upper_bias": float(np.quantile(resid, 0.9)) if len(resid) > 0 else 0.0,
        "beta_uncertainty": 1.0,
        "tau_delta": 0.10,
        "tau_novelty": 0.18,
        "lambda_novelty": 0.25,
        "action_low_risk": 0.35,
        "action_high_risk": 2.10,
        "novelty_scale": 0.20,
        "offline_ratio": offline_ratio,
        "split_seed": split_seed,
        "num_windows": num_windows,
        "train_samples": train_samples,
        "eval_samples": eval_samples,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "policy_path": str(out_path),
        "risk_samples": len(risk_x_train),
        "action_samples": len(action_x_train),
        "domains": list(domain_centroids.keys()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
