"""
Final Image-Classification DA experiment (your drift-prediction method).

Difference from previous prototype:
1) No dependency on ConvertNet/EdgeTA pretrained checkpoints.
2) Must load a source-domain pretrained ViT checkpoint.
3) Run many streaming windows by cyclic target domains.
"""

from __future__ import annotations

import csv
import json
import os
import random
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from transformers import ViTConfig, ViTForImageClassification

from utils.dl.common.env import set_random_seed
from utils.common.exp import get_res_save_dir
from utils.common.data_record import write_json
from utils.common.log import logger

from applications.image_classification.controller import ACTION_SPACE, DriftRiskController
from applications.image_classification.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
torch.set_num_threads(4)


SOURCE_CKPT_DEFAULT = 'checkpoints/image_classification/source_vit.pt'
SOURCE_ROOT_DEFAULT = 'data/raw/synsigns/train_ImageFolder/'
STREAM_ROOT = os.getenv('DA_GTSRB_STREAM', 'data/streams/gtsrb')
DOMAINS = ['clear', 'fog', 'rain', 'night']


def _build_tfms():
    train_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    return train_tfm, eval_tfm


def _sample_subset(dataset, n: int, seed: int):
    n = min(n, len(dataset))
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(dataset), size=n, replace=False).tolist()
    return Subset(dataset, idx)


def _build_window_loaders(domain: str, train_n: int, eval_n: int, bs: int, workers: int, seed: int):
    train_tfm, eval_tfm = _build_tfms()
    droot = os.path.join(STREAM_ROOT, domain)
    train_ds_full = ImageFolder(droot, transform=train_tfm)
    eval_ds_full = ImageFolder(droot, transform=eval_tfm)
    train_ds = _sample_subset(train_ds_full, train_n, seed)
    eval_ds = _sample_subset(eval_ds_full, eval_n, seed + 13)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True)
    eval_loader = DataLoader(eval_ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
    return train_loader, eval_loader


def _build_source_replay_loader(root: str, n_samples: int, bs: int, workers: int, seed: int):
    train_tfm, _ = _build_tfms()
    ds_full = ImageFolder(root, transform=train_tfm)
    ds = _sample_subset(ds_full, n_samples, seed)
    return DataLoader(ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True)


def _infinite_iterator(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def _accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x).logits
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return float(correct / max(total, 1))


def _freeze_for_action(model: nn.Module, action_name: str):
    for p in model.parameters():
        p.requires_grad = False
    # Always allow classifier head adaptation.
    for p in model.classifier.parameters():
        p.requires_grad = True

    if action_name == 'A1':
        return
    elif action_name == 'A2':
        for blk in model.vit.encoder.layer[-2:]:
            for p in blk.parameters():
                p.requires_grad = True
    elif action_name == 'A3':
        for blk in model.vit.encoder.layer[-4:]:
            for p in blk.parameters():
                p.requires_grad = True


def _unsupervised_adapt(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    action_name: str,
    num_steps: int,
    lr: float,
    source_replay_iter,
    lambda_src: float,
    anchor_params: Dict[str, torch.Tensor],
    lambda_l2: float,
    pseudo_thresh: float,
    iter_eval_every: int,
    eval_loader: DataLoader,
    clear_guard_loader: DataLoader,
    round_id: int,
    domain_name: str,
    robust_risk: float,
    iteration_history: List[Dict],
):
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
        for x, _ in train_loader:
            x = x.to(device, non_blocking=True)
            logits = model(x).logits
            # DA无标签：置信度阈值伪标签，减轻错误自训练带来的遗忘/漂移放大
            p = torch.softmax(logits, dim=1)
            conf, pseudo = p.max(dim=1)
            mask = conf > pseudo_thresh
            if mask.any():
                loss_t = F.cross_entropy(logits[mask], pseudo[mask])
            else:
                loss_t = torch.zeros((), device=device)

            # 源域回放：抑制灾难遗忘（可选）
            loss_src = torch.zeros((), device=device)
            if source_replay_iter is not None and lambda_src > 0.0:
                xs, ys = next(source_replay_iter)
                xs = xs.to(device, non_blocking=True)
                ys = ys.to(device, non_blocking=True)
                logits_s = model(xs).logits
                loss_src = F.cross_entropy(logits_s, ys)

            # 参数锚定：防止偏离源域初始化过远
            loss_l2 = torch.zeros((), device=device)
            if lambda_l2 > 0.0:
                for n, p_cur in model.named_parameters():
                    if not p_cur.requires_grad:
                        continue
                    loss_l2 = loss_l2 + (p_cur - anchor_params[n]).pow(2).mean()

            loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % max(iter_eval_every, 1) == 0 or step == num_steps:
                iter_after_acc = _accuracy(model, eval_loader, device)
                iter_clear_after_acc = _accuracy(model, clear_guard_loader, device)
                iteration_history.append(
                    {
                        'round': int(round_id),
                        'target_domain': domain_name,
                        'action': action_name,
                        'adapt_iter': int(step),
                        'robust_risk': float(robust_risk),
                        'loss_total': float(loss.detach().item()),
                        'loss_t': float(loss_t.detach().item()),
                        'loss_src': float(loss_src.detach().item()),
                        'loss_l2': float(loss_l2.detach().item()),
                        'iter_after_acc': float(iter_after_acc),
                        'iter_clear_after_acc': float(iter_clear_after_acc),
                        'rollback': 0,
                    }
                )
            if step >= num_steps:
                break


def _build_action_steps(action_name: str) -> int:
    table = {
        'A0': int(os.environ.get('DA_A0_STEPS', '0')),
        'A1': int(os.environ.get('DA_A1_STEPS', '12')),
        'A2': int(os.environ.get('DA_A2_STEPS', '30')),
        'A3': int(os.environ.get('DA_A3_STEPS', '60')),
    }
    return int(table[action_name])


def _load_source_model(ckpt_path: str, device: torch.device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f'Source pretrained checkpoint not found: {ckpt_path}\n'
            f'Please run source pretraining first (see README).'
        )
    state = torch.load(ckpt_path, map_location='cpu')
    num_labels = int(state.get('num_labels', 42))
    # Avoid mandatory internet dependency: default to local/random config.
    if os.environ.get('DA_LOAD_BACKBONE', '0') == '1':
        backbone = os.environ.get('DA_VIT_BACKBONE', 'google/vit-base-patch16-224')
        try:
            model = ViTForImageClassification.from_pretrained(
                backbone,
                num_labels=num_labels,
                ignore_mismatched_sizes=True,
            )
        except Exception as e:
            logger.warning(f'failed to load backbone ({backbone}), fallback to random config: {e}')
            model = ViTForImageClassification(ViTConfig(num_labels=num_labels))
    else:
        model = ViTForImageClassification(ViTConfig(num_labels=num_labels))
    model.load_state_dict(state['model_state_dict'], strict=False)
    model.to(device)
    return model


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'final-da')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '5'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '64'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '8'))
    train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '4096'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '1024'))
    lr = float(os.environ.get('DA_LR', '1e-5'))
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    source_root = os.environ.get('DA_SOURCE_ROOT', SOURCE_ROOT_DEFAULT)

    use_source_replay = os.environ.get('DA_USE_SOURCE_REPLAY', '1') == '1'
    source_replay_samples = int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '2048'))
    source_replay_bs = int(os.environ.get('DA_SOURCE_REPLAY_BATCH', '32'))
    lambda_src = float(os.environ.get('DA_LAMBDA_SRC', '0.7'))
    lambda_l2 = float(os.environ.get('DA_LAMBDA_L2', '1e-4'))
    pseudo_thresh = float(os.environ.get('DA_PSEUDO_THRESH', '0.70'))
    clear_guard_max_drop = float(os.environ.get('DA_CLEAR_GUARD_MAX_DROP', '0.02'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '5'))

    model = _load_source_model(source_ckpt, device)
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

    source_replay_iter = None
    if use_source_replay:
        src_loader = _build_source_replay_loader(
            root=source_root,
            n_samples=source_replay_samples,
            bs=source_replay_bs,
            workers=workers,
            seed=2027,
        )
        source_replay_iter = _infinite_iterator(src_loader)

    _, clear_guard_loader = _build_window_loaders(
        domain='clear',
        train_n=min(train_samples, 2048),
        eval_n=int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', str(max(1024, eval_samples)))),
        bs=bs,
        workers=workers,
        seed=42,
    )

    stream_domains: List[str] = []
    for _ in range(num_cycles):
        for d in DOMAINS:
            for _w in range(windows_per_domain):
                stream_domains.append(d)

    for rid, domain in enumerate(stream_domains):
        domain_name = f'GTSRB-{domain}'
        seed = 1000 + rid
        train_loader, eval_loader = _build_window_loaders(
            domain=domain,
            train_n=train_samples,
            eval_n=eval_samples,
            bs=bs,
            workers=workers,
            seed=seed,
        )

        severity = controller.estimate_severity(domain_name)
        drift_slope = severity - prev_severity
        gpu_load = history[-1]['avg_gpu_util'] / 100.0 if len(history) > 0 else 0.15
        mu, unc, risk = controller.predict_risk(
            severity=severity,
            drift_slope=drift_slope,
            recent_fail_rate=rolling_fail,
            gpu_load=gpu_load,
        )
        novelty = controller.estimate_novelty(domain_name, unc)
        robust_risk = controller.robust_risk(risk, novelty)
        action = controller.select_action(robust_risk)

        # 抗遗忘动作抑制：若前一轮高强度更新且精度下降，则本轮降级
        if prev_action == 'A3' and prev_delta_acc < 0:
            action = ACTION_SPACE['A2']
        # 风险较低时避免过度更新
        if robust_risk < float(os.environ.get('DA_LOW_RISK_TH', '2.0')) and action.name == 'A3':
            action = ACTION_SPACE['A2']

        action_steps = _build_action_steps(action.name)

        before_acc = _accuracy(model, eval_loader, device)
        clear_before = _accuracy(model, clear_guard_loader, device)
        pre_state = deepcopy(model.state_dict())
        t0 = time.time()
        monitor.start()
        iteration_history.append(
            {
                'round': int(rid),
                'target_domain': domain_name,
                'action': action.name,
                'adapt_iter': 0,
                'robust_risk': float(robust_risk),
                'loss_total': 0.0,
                'loss_t': 0.0,
                'loss_src': 0.0,
                'loss_l2': 0.0,
                'iter_after_acc': float(before_acc),
                'iter_clear_after_acc': float(clear_before),
                'rollback': 0,
            }
        )
        _unsupervised_adapt(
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
            pseudo_thresh=pseudo_thresh,
            iter_eval_every=iter_eval_every,
            eval_loader=eval_loader,
            clear_guard_loader=clear_guard_loader,
            round_id=rid,
            domain_name=domain_name,
            robust_risk=robust_risk,
            iteration_history=iteration_history,
        )
        after_acc = _accuracy(model, eval_loader, device)
        clear_after = _accuracy(model, clear_guard_loader, device)
        rollback = 0
        if clear_after < clear_before - clear_guard_max_drop:
            # clear域保护：显著掉点则回滚到本轮更新前，减轻灾难遗忘
            model.load_state_dict(pre_state)
            after_acc = _accuracy(model, eval_loader, device)
            clear_after = _accuracy(model, clear_guard_loader, device)
            rollback = 1
            iteration_history.append(
                {
                    'round': int(rid),
                    'target_domain': domain_name,
                    'action': action.name,
                    'adapt_iter': -1,
                    'robust_risk': float(robust_risk),
                    'loss_total': 0.0,
                    'loss_t': 0.0,
                    'loss_src': 0.0,
                    'loss_l2': 0.0,
                    'iter_after_acc': float(after_acc),
                    'iter_clear_after_acc': float(clear_after),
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

        row = {
            'round': rid,
            'target_domain': domain_name,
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
            'clear_before_acc': float(clear_before),
            'clear_after_acc': float(clear_after),
            'rollback': rollback,
            'retraining_time_s': float(elapsed),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(
            f"[round={rid}] {domain_name} action={action.name} steps={action_steps} "
            f"acc={before_acc:.4f}->{after_acc:.4f}"
        )
        prev_action = action.name
        prev_delta_acc = float(delta_acc)

    csv_path = os.path.join(log_dir, 'round_metrics.csv')
    if len(history) > 0:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    iter_csv_path = os.path.join(log_dir, 'iteration_metrics.csv')
    if len(iteration_history) > 0:
        with open(iter_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys()))
            writer.writeheader()
            writer.writerows(iteration_history)

    summary = {
        'num_rounds': len(history),
        'num_cycles': num_cycles,
        'windows_per_domain': windows_per_domain,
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
