"""
Final labeled CL image-classification experiment.
"""

from __future__ import annotations

import csv
import json
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.image_classification.controller import ACTION_SPACE, DriftRiskController
from applications.image_classification.resource_monitor import NvidiaResourceMonitor
from applications.image_classification.class_incremental_data import (
    SOURCE_CKPT_DEFAULT,
    SOURCE_ROOT_DEFAULT,
    accuracy,
    accuracy_and_uncertainty,
    build_source_loader,
    build_stream_tasks,
    build_task_loaders,
    infinite_iterator,
    load_source_model,
    parse_task_order,
)

set_random_seed(1)
torch.set_num_threads(4)


def _freeze_for_action(model, action_name: str):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    if action_name == 'A1':
        return
    if action_name == 'A2':
        for blk in model.vit.encoder.layer[-2:]:
            for p in blk.parameters():
                p.requires_grad = True
    elif action_name == 'A3':
        for blk in model.vit.encoder.layer[-4:]:
            for p in blk.parameters():
                p.requires_grad = True


def _supervised_adapt(model, train_loader, device, action_name, num_steps, lr, source_replay_iter, lambda_src, anchor_params, lambda_l2, iter_eval_every, eval_loader, source_guard_loader, round_id, display_name, robust_risk, iteration_history):
    if action_name == 'A0' or num_steps <= 0:
        return
    _freeze_for_action(model, action_name)
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    step = 0
    while step < num_steps:
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            loss_t = model(x, labels=y).loss
            loss_src = torch.zeros((), device=device)
            if source_replay_iter is not None and lambda_src > 0.0:
                xs, ys = next(source_replay_iter)
                xs = xs.to(device, non_blocking=True)
                ys = ys.to(device, non_blocking=True)
                loss_src = model(xs, labels=ys).loss
            loss_l2 = torch.zeros((), device=device)
            if lambda_l2 > 0.0:
                for name, cur in model.named_parameters():
                    if cur.requires_grad:
                        loss_l2 = loss_l2 + (cur - anchor_params[name]).pow(2).mean()
            loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % max(iter_eval_every, 1) == 0 or step == num_steps:
                iter_after = accuracy(model, eval_loader, device)
                iter_guard = accuracy(model, source_guard_loader, device)
                iteration_history.append(
                    {
                        'round': int(round_id),
                        'target_domain': display_name,
                        'action': action_name,
                        'adapt_iter': int(step),
                        'robust_risk': float(robust_risk),
                        'loss_total': float(loss.detach().item()),
                        'loss_t': float(loss_t.detach().item()),
                        'loss_src': float(loss_src.detach().item()),
                        'loss_l2': float(loss_l2.detach().item()),
                        'iter_after_acc': float(iter_after),
                        'iter_clear_after_acc': float(iter_guard),
                        'rollback': 0,
                    }
                )
            if step >= num_steps:
                break


def _build_action_steps(action_name: str) -> int:
    table = {
        'A0': int(os.environ.get('CL_A0_STEPS', '0')),
        'A1': int(os.environ.get('CL_A1_STEPS', '12')),
        'A2': int(os.environ.get('CL_A2_STEPS', '30')),
        'A3': int(os.environ.get('CL_A3_STEPS', '60')),
    }
    return int(table[action_name])


def _estimate_task_severity(task_name: str) -> float:
    table = {
        'speed-limit': 0.18,
        'prohibition': 0.36,
        'warning': 0.62,
        'mandatory-other': 0.52,
    }
    return float(table.get(task_name, 0.45))


def _estimate_task_novelty(task_name: str, uncertainty: float, seen_tasks: Set[str]) -> float:
    unseen_bonus = 0.18 if task_name not in seen_tasks else 0.0
    return float(min(1.0, unseen_bonus + 0.35 * uncertainty))


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('CL_GPU_IDX', '0'))
    out_tag = os.environ.get('CL_TAG', 'final-cl')
    num_cycles = int(os.environ.get('CL_NUM_CYCLES', '5'))
    windows_per_task = int(os.environ.get('CL_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('CL_BATCH_SIZE', '64'))
    workers = int(os.environ.get('CL_NUM_WORKERS', '8'))
    train_samples = int(os.environ.get('CL_TRAIN_SAMPLES_PER_WINDOW', '4096'))
    eval_samples = int(os.environ.get('CL_EVAL_SAMPLES_PER_WINDOW', '1024'))
    lr = float(os.environ.get('CL_LR', '1e-5'))
    source_ckpt = os.environ.get('CL_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    source_root = os.environ.get('CL_SOURCE_ROOT', SOURCE_ROOT_DEFAULT)
    use_source_replay = os.environ.get('CL_USE_SOURCE_REPLAY', '1') == '1'
    source_replay_samples = int(os.environ.get('CL_SOURCE_REPLAY_SAMPLES', '2048'))
    source_replay_bs = int(os.environ.get('CL_SOURCE_REPLAY_BATCH', '32'))
    source_guard_samples = int(os.environ.get('CL_SOURCE_GUARD_SAMPLES', '2048'))
    lambda_src = float(os.environ.get('CL_LAMBDA_SRC', '0.7'))
    lambda_l2 = float(os.environ.get('CL_LAMBDA_L2', '1e-4'))
    clear_guard_max_drop = float(os.environ.get('CL_CLEAR_GUARD_MAX_DROP', '0.02'))
    iter_eval_every = int(os.environ.get('CL_ITER_EVAL_EVERY', '5'))

    model = load_source_model(source_ckpt, device)
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    controller = DriftRiskController()
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    prev_severity = 0.0
    rolling_fail = 0.0
    prev_action = 'A0'
    prev_delta_acc = 0.0
    seen_tasks: Set[str] = set()

    source_replay_iter = None
    if use_source_replay:
        src_loader = build_source_loader(source_root, source_replay_samples, source_replay_bs, workers, 2027, eval_mode=False)
        source_replay_iter = infinite_iterator(src_loader)

    source_guard_loader = build_source_loader(source_root, source_guard_samples, bs, workers, 42, eval_mode=True)
    stream_tasks = build_stream_tasks(num_cycles, windows_per_task, parse_task_order())

    for rid, task_name in enumerate(stream_tasks):
        display_name = f'GTSRB-{task_name}'
        seed = 1000 + rid
        train_loader, eval_loader = build_task_loaders(task_name, train_samples, eval_samples, bs, workers, seed)

        before_acc, model_unc = accuracy_and_uncertainty(model, eval_loader, device)
        guard_before = accuracy(model, source_guard_loader, device)
        severity = _estimate_task_severity(task_name)
        drift_slope = severity - prev_severity
        gpu_load = history[-1]['avg_gpu_util'] / 100.0 if len(history) > 0 else 0.15
        mu, unc_pred, risk = controller.predict_risk(severity, drift_slope, rolling_fail, gpu_load)
        unc = 0.5 * float(unc_pred) + 0.5 * float(model_unc)
        risk = float(risk + 2.5 * max(0.0, model_unc - 0.15))
        novelty = _estimate_task_novelty(task_name, unc, seen_tasks)
        robust_risk = controller.robust_risk(risk, novelty)
        action = controller.select_action(robust_risk)
        if prev_action == 'A3' and prev_delta_acc < 0:
            action = ACTION_SPACE['A2']
        if robust_risk < float(os.environ.get('CL_LOW_RISK_TH', '2.0')) and action.name == 'A3':
            action = ACTION_SPACE['A2']
        action_steps = _build_action_steps(action.name)
        pre_state = deepcopy(model.state_dict())

        iteration_history.append(
            {
                'round': int(rid),
                'target_domain': display_name,
                'action': action.name,
                'adapt_iter': 0,
                'robust_risk': float(robust_risk),
                'loss_total': 0.0,
                'loss_t': 0.0,
                'loss_src': 0.0,
                'loss_l2': 0.0,
                'iter_after_acc': float(before_acc),
                'iter_clear_after_acc': float(guard_before),
                'rollback': 0,
            }
        )

        t0 = time.time()
        monitor.start()
        _supervised_adapt(
            model=model,
            train_loader=train_loader,
            device=device,
            action_name=action.name,
            num_steps=action_steps,
            lr=lr,
            source_replay_iter=source_replay_iter,
            lambda_src=lambda_src,
            anchor_params=anchor_params,
            lambda_l2=lambda_l2,
            iter_eval_every=iter_eval_every,
            eval_loader=eval_loader,
            source_guard_loader=source_guard_loader,
            round_id=rid,
            display_name=display_name,
            robust_risk=robust_risk,
            iteration_history=iteration_history,
        )
        after_acc = accuracy(model, eval_loader, device)
        guard_after = accuracy(model, source_guard_loader, device)
        rollback = 0
        if guard_after < guard_before - clear_guard_max_drop:
            model.load_state_dict(pre_state)
            after_acc = accuracy(model, eval_loader, device)
            guard_after = accuracy(model, source_guard_loader, device)
            rollback = 1
            iteration_history.append(
                {
                    'round': int(rid),
                    'target_domain': display_name,
                    'action': action.name,
                    'adapt_iter': -1,
                    'robust_risk': float(robust_risk),
                    'loss_total': 0.0,
                    'loss_t': 0.0,
                    'loss_src': 0.0,
                    'loss_l2': 0.0,
                    'iter_after_acc': float(after_acc),
                    'iter_clear_after_acc': float(guard_after),
                    'rollback': 1,
                }
            )
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()
        delta_acc = after_acc - before_acc
        fail = max(0.0, 1.0 - after_acc)
        rolling_fail = 0.7 * rolling_fail + 0.3 * fail
        prev_severity = severity
        seen_tasks.add(task_name)

        history.append(
            {
                'round': rid,
                'target_domain': display_name,
                'action': action.name,
                'action_steps': action_steps,
                'severity': severity,
                'risk_mean': mu,
                'uncertainty': unc,
                'risk_score': risk,
                'novelty': novelty,
                'robust_risk': robust_risk,
                'before_acc': float(before_acc),
                'after_acc': float(after_acc),
                'delta_acc': float(delta_acc),
                'clear_before_acc': float(guard_before),
                'clear_after_acc': float(guard_after),
                'rollback': rollback,
                'retraining_time_s': float(elapsed),
                **res_m,
            }
        )
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {display_name} action={action.name} steps={action_steps} acc={before_acc:.4f}->{after_acc:.4f}')
        prev_action = action.name
        prev_delta_acc = float(delta_acc)

    with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys()))
        writer.writeheader()
        writer.writerows(iteration_history)

    summary = {
        'num_rounds': len(history),
        'num_cycles': num_cycles,
        'windows_per_domain': windows_per_task,
        'avg_before_acc': float(sum(h['before_acc'] for h in history) / max(len(history), 1)),
        'avg_after_acc': float(sum(h['after_acc'] for h in history) / max(len(history), 1)),
        'avg_delta_acc': float(sum(h['delta_acc'] for h in history) / max(len(history), 1)),
        'total_energy_j': float(sum(h['energy_j'] for h in history)),
        'avg_gpu_mem_mb': float(sum(h['avg_gpu_mem_mb'] for h in history) / max(len(history), 1)),
        'num_iteration_records': len(iteration_history),
        'iter_eval_every': int(iter_eval_every),
    }
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
