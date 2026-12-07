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
from torch.utils.data import DataLoader

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir

from applications.object_detection.bdd100k import (
    BDDDetectionDataset,
    collate_fn,
    compute_window_features,
    evaluate_map50,
    make_detector,
    make_pseudo_targets,
    move_targets_to_device,
    optimizer_for_trainable,
    seed_all,
    set_trainable_components,
)
from applications.object_detection.controller import DriftRiskController
from applications.object_detection.resource_monitor import NvidiaResourceMonitor


WORK_ROOT = Path(os.environ.get('DA_BDD_WORK_ROOT', 'data/streams/bdd100k'))
SOURCE_CKPT = Path(os.environ.get('DA_SOURCE_CKPT', 'checkpoints/object_detection/source_fasterrcnn_bdd_daytime.pt'))
TARGET_DOMAINS = [x.strip() for x in os.environ.get('DA_TARGET_DOMAINS', 'cloudy,rain,snow,night').split(',') if x.strip()]


def _infer_detector_arch(state: Dict[str, torch.Tensor]) -> str:
    keys = list(state.keys())
    if any(k.startswith('backbone.body.0.0.') or '.block.' in k for k in keys):
        return 'mobilenet_v3_fpn'
    return 'resnet50_fpn'


def _load_model(device: torch.device):
    if not SOURCE_CKPT.exists():
        raise FileNotFoundError(f'源域 checkpoint 不存在：{SOURCE_CKPT}。请先运行 train_detector.py 或提供蒸馏 student checkpoint。')
    ckpt = torch.load(SOURCE_CKPT, map_location='cpu')
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    arch = os.environ.get('DA_DET_ARCH') or _infer_detector_arch(state)
    model = make_detector(arch=arch).to(device)
    model.load_state_dict(state, strict=True)
    print(f'loaded detector: arch={arch}, ckpt={SOURCE_CKPT}')
    return model


def _make_loader(manifest: Path, domain: str, limit: int, batch_size: int, resize_short: int, max_size: int, unlabeled: bool, seed: int, workers: int):
    ds = BDDDetectionDataset(
        manifest,
        domains=[domain],
        resize_short=resize_short,
        max_size=max_size,
        unlabeled=unlabeled,
        limit=limit,
        shuffle_seed=seed,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=unlabeled, num_workers=workers, collate_fn=collate_fn)


def _component_sensitivities(risk_info: Dict[str, float], pseudo_ratio: float, before_map50: float) -> Dict[str, float]:
    sev = float(risk_info.get('severity', 0.0))
    novelty = float(risk_info.get('novelty', 0.0))
    low_conf = max(0.0, 1.0 - pseudo_ratio)
    weak_perf = max(0.0, 0.35 - before_map50)
    return {
        'roi_heads': 0.55 * sev + 0.35 * low_conf + 0.10 * weak_perf,
        'rpn': 0.45 * sev + 0.35 * novelty + 0.20 * low_conf,
        'backbone_fpn': 0.40 * novelty + 0.35 * sev + 0.25 * weak_perf,
    }


def _append_iteration_record(
    iteration_history: List[Dict[str, object]],
    round_id: int,
    domain: str,
    action_name: str,
    components: List[str],
    adapt_iter: int,
    robust_risk: float,
    metrics: Dict[str, float],
    loss_total: float = 0.0,
    loss_pseudo: float = 0.0,
    loss_src: float = 0.0,
    pseudo_ratio: float = 0.0,
    pseudo_score: float = 0.0,
    rollback: int = 0,
) -> None:
    iteration_history.append({
        'round': int(round_id),
        'target_domain': domain,
        'action': action_name,
        'components': '+'.join(components),
        'adapt_iter': int(adapt_iter),
        'robust_risk': float(robust_risk),
        'loss_total': float(loss_total),
        'loss_pseudo': float(loss_pseudo),
        'loss_src': float(loss_src),
        'pseudo_ratio': float(pseudo_ratio),
        'pseudo_score': float(pseudo_score),
        'iter_after_map50': float(metrics['map50']),
        'num_eval_images': float(metrics.get('num_eval_images', 0.0)),
        'rollback': int(rollback),
    })


def _adapt_one_window(
    model,
    train_loader,
    source_loader,
    components: List[str],
    steps: int,
    device,
    lr: float,
    pseudo_thr: float,
    lambda_src: float,
    eval_loader,
    round_id: int,
    domain: str,
    action_name: str,
    robust_risk: float,
    iteration_history: List[Dict[str, object]],
    iter_eval_every: int,
):
    if steps <= 0 or not components:
        return {'loss_total': 0.0, 'loss_pseudo': 0.0, 'loss_src': 0.0, 'pseudo_ratio': 0.0, 'pseudo_score': 0.0}
    set_trainable_components(model, components)
    optimizer = optimizer_for_trainable(model, lr=lr)
    if optimizer is None:
        return {'loss_total': 0.0, 'loss_pseudo': 0.0, 'loss_src': 0.0, 'pseudo_ratio': 0.0, 'pseudo_score': 0.0}
    source_iter = iter(source_loader) if source_loader is not None else None
    total_loss = total_pseudo_loss = total_src_loss = total_ratio = total_score = 0.0
    done = 0
    train_iter = iter(train_loader)
    iter_eval_every = max(int(iter_eval_every), 1)
    for step in range(1, steps + 1):
        try:
            images, _ = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            images, _ = next(train_iter)
        images = [x.to(device) for x in images]
        model.eval()
        with torch.no_grad():
            preds = model(images)
            pseudo_targets, ratio, pseudo_score = make_pseudo_targets(preds, images, pseudo_thr)

        loss_value = pseudo_loss_value = src_loss_value = 0.0
        if sum(int(t['labels'].numel()) for t in pseudo_targets) > 0:
            model.train()
            pseudo_loss_dict = model(images, pseudo_targets)
            pseudo_loss = sum(v for v in pseudo_loss_dict.values())
            src_loss = torch.tensor(0.0, device=device)
            if source_iter is not None and lambda_src > 0:
                try:
                    src_images, src_targets = next(source_iter)
                except StopIteration:
                    source_iter = iter(source_loader)
                    src_images, src_targets = next(source_iter)
                src_images = [x.to(device) for x in src_images]
                src_targets = move_targets_to_device(src_targets, device)
                src_loss = sum(v for v in model(src_images, src_targets).values())
            loss = pseudo_loss + lambda_src * src_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
            optimizer.step()
            loss_value = float(loss.detach().cpu())
            pseudo_loss_value = float(pseudo_loss.detach().cpu())
            src_loss_value = float(src_loss.detach().cpu())
            total_loss += loss_value
            total_pseudo_loss += pseudo_loss_value
            total_src_loss += src_loss_value

        total_ratio += ratio
        total_score += pseudo_score
        done += 1
        if step % iter_eval_every == 0 or step == steps:
            metrics = evaluate_map50(model, eval_loader, device)
            _append_iteration_record(
                iteration_history, round_id, domain, action_name, components, step, robust_risk, metrics,
                loss_total=loss_value, loss_pseudo=pseudo_loss_value, loss_src=src_loss_value,
                pseudo_ratio=ratio, pseudo_score=pseudo_score, rollback=0,
            )
    return {
        'loss_total': total_loss / max(done, 1),
        'loss_pseudo': total_pseudo_loss / max(done, 1),
        'loss_src': total_src_loss / max(done, 1),
        'pseudo_ratio': total_ratio / max(done, 1),
        'pseudo_score': total_score / max(done, 1),
    }


def main() -> None:
    seed = int(os.environ.get('DA_SEED', '1'))
    seed_all(seed)
    torch.set_num_threads(int(os.environ.get('DA_TORCH_THREADS', '4')))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_manifest = Path(os.environ.get('DA_TRAIN_MANIFEST', str(WORK_ROOT / 'manifests' / 'train_manifest.json')))
    val_manifest = Path(os.environ.get('DA_VAL_MANIFEST', str(WORK_ROOT / 'manifests' / 'val_manifest.json')))
    resize_short = int(os.environ.get('DA_DET_RESIZE_SHORT', '480'))
    max_size = int(os.environ.get('DA_DET_MAX_SIZE', '800'))
    batch_size = int(os.environ.get('DA_BATCH_SIZE', '2'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '2'))
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '3'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    train_limit = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '120'))
    eval_limit = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '120'))
    source_replay_limit = int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '160'))
    lr = float(os.environ.get('DA_LR', '0.001'))
    pseudo_thr = float(os.environ.get('DA_PSEUDO_THRESH', '0.70'))
    lambda_src = float(os.environ.get('DA_LAMBDA_SRC', '0.50'))
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    tag = os.environ.get('DA_TAG', 'ours-det-bdd')
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '3'))

    res_dir = Path(get_res_save_dir(__file__, tag=tag))
    res_dir.mkdir(parents=True, exist_ok=True)
    model = _load_model(device)
    controller = DriftRiskController()
    source_loader = _make_loader(train_manifest, 'daytime', source_replay_limit, batch_size, resize_short, max_size, False, seed + 91, workers)

    rows = []
    iteration_history: List[Dict[str, object]] = []
    prev_domain = None
    round_id = 0
    best_state = deepcopy(model.state_dict())
    best_avg = -1.0
    for cycle in range(num_cycles):
        for domain in TARGET_DOMAINS:
            for w in range(windows_per_domain):
                round_id += 1
                sample_seed = seed + cycle * 1000 + TARGET_DOMAINS.index(domain) * 100 + w
                train_loader = _make_loader(train_manifest, domain, train_limit, batch_size, resize_short, max_size, True, sample_seed, workers)
                eval_loader = _make_loader(val_manifest, domain, eval_limit, 1, resize_short, max_size, False, sample_seed + 17, workers)

                before = evaluate_map50(model, eval_loader, device)
                z = compute_window_features(model, train_loader, device, max_batches=int(os.environ.get('DA_FEATURE_MAX_BATCHES', '8')))
                risk_info = controller.observe_window(z, domain_changed=(prev_domain is not None and prev_domain != domain))
                warm_sens = _component_sensitivities(risk_info, pseudo_ratio=0.0, before_map50=before['map50'])
                action = controller.select_action(risk_info['robust_risk'])
                components = controller.select_components(action, warm_sens)
                steps = int(os.environ.get(f'DA_{action.name}_STEPS', str(action.num_iters)))
                _append_iteration_record(
                    iteration_history, round_id, domain, action.name, components, 0, risk_info['robust_risk'], before, rollback=0
                )

                monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
                monitor.start()
                t0 = time.time()
                old_state = deepcopy(model.state_dict())
                adapt = _adapt_one_window(
                    model, train_loader, source_loader, components, steps, device, lr, pseudo_thr, lambda_src,
                    eval_loader, round_id, domain, action.name, risk_info['robust_risk'], iteration_history, iter_eval_every,
                )
                elapsed = time.time() - t0
                monitor.stop()
                resource = monitor.summarize()

                after = evaluate_map50(model, eval_loader, device)
                if bool(int(os.environ.get('DA_ROLLBACK_ON_DROP', '1'))) and after['map50'] + float(os.environ.get('DA_MAX_ALLOWED_DROP', '0.03')) < before['map50']:
                    model.load_state_dict(old_state)
                    after = evaluate_map50(model, eval_loader, device)
                    rollback = 1
                else:
                    rollback = 0

                recent_avg = after['map50'] if best_avg < 0 else 0.8 * best_avg + 0.2 * after['map50']
                if recent_avg >= best_avg:
                    best_avg = recent_avg
                    best_state = deepcopy(model.state_dict())
                elif bool(int(os.environ.get('DA_RECOVER_BEST_ON_LARGE_DROP', '1'))) and after['map50'] + 0.08 < best_avg:
                    model.load_state_dict(best_state)
                    after = evaluate_map50(model, eval_loader, device)
                    rollback = 2

                _append_iteration_record(
                    iteration_history, round_id, domain, action.name, components, steps, risk_info['robust_risk'], after,
                    loss_total=adapt['loss_total'], loss_pseudo=adapt['loss_pseudo'], loss_src=adapt['loss_src'],
                    pseudo_ratio=adapt['pseudo_ratio'], pseudo_score=adapt['pseudo_score'], rollback=rollback,
                )

                row = {
                    'round': round_id,
                    'cycle': cycle,
                    'window_in_domain': w,
                    'domain': domain,
                    'action': action.name,
                    'components': '+'.join(components),
                    'steps': steps,
                    'before_map50': before['map50'],
                    'after_map50': after['map50'],
                    'delta_map50': after['map50'] - before['map50'],
                    'severity': risk_info['severity'],
                    'pred_severity': risk_info['pred_severity'],
                    'risk_mean': risk_info['risk_mean'],
                    'uncertainty': risk_info['uncertainty'],
                    'novelty': risk_info['novelty'],
                    'risk_score': risk_info['risk_score'],
                    'robust_risk': risk_info['robust_risk'],
                    'loss_total': adapt['loss_total'],
                    'loss_pseudo': adapt['loss_pseudo'],
                    'loss_src': adapt['loss_src'],
                    'pseudo_ratio': adapt['pseudo_ratio'],
                    'pseudo_score': adapt['pseudo_score'],
                    'rollback': rollback,
                    'retraining_time_s': elapsed,
                    **resource,
                }
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False))
                controller.commit_window(z, risk_info)
                prev_domain = domain

    if rows:
        csv_path = res_dir / 'round_metrics.csv'
        with csv_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    write_json(str(res_dir / 'round_metrics.json'), rows, backup=False)
    if iteration_history:
        iter_csv_path = res_dir / 'iteration_metrics.csv'
        with iter_csv_path.open('w', newline='', encoding='utf-8') as f:
            fieldnames = list(dict.fromkeys(k for row in iteration_history for k in row.keys()))
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(iteration_history)
    write_json(str(res_dir / 'iteration_metrics.json'), iteration_history, backup=False)
    summary = {
        'source_ckpt': str(SOURCE_CKPT),
        'target_domains': TARGET_DOMAINS,
        'num_rounds': len(rows),
        'num_iteration_records': len(iteration_history),
        'mean_before_map50': float(np.mean([r['before_map50'] for r in rows])) if rows else 0.0,
        'mean_after_map50': float(np.mean([r['after_map50'] for r in rows])) if rows else 0.0,
        'last_after_map50': float(rows[-1]['after_map50']) if rows else 0.0,
        'result_dir': str(res_dir),
    }
    write_json(str(res_dir / 'summary.json'), summary, backup=False)
    print(f'result_dir={res_dir}')


if __name__ == '__main__':
    main()
