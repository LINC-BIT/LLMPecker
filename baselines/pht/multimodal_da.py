from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.multimodal.da_baselines import build_loader, finalize_summary, forward_backbone, get_stream_domains, prepare_common_runtime, save_standard_outputs
from applications.multimodal.driver_attention import DATA_ROOT_DEFAULT, DOMAINS, MODEL_ROOT_DEFAULT, SOURCE_CKPT_DEFAULT, evaluate_accuracy, set_seed
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
set_seed(1)
torch.set_num_threads(4)


@torch.no_grad()
def _collect_window_logits(model, loader, device: torch.device) -> torch.Tensor:
    logits_list = []
    for batch in loader:
        logits, _, _ = forward_backbone(model, batch, device)
        logits_list.append(logits.detach().cpu())
    return torch.cat(logits_list, dim=0) if logits_list else torch.empty((0, model.classifier.out_features))


@torch.no_grad()
def _pht_move_bias(model, train_loader, device, source_bias: torch.Tensor, region_frac: float, min_region: int, max_bias_shift: float, step_size: float, source_anchor: float):
    logits = _collect_window_logits(model, train_loader, device)
    if logits.numel() == 0:
        return {'num_updated_classes': 0, 'mean_abs_bias_shift': 0.0}
    num_samples, num_classes = logits.shape
    quota = max(int(region_frac * num_samples), int(min_region))
    top2_vals, top2_idx = torch.topk(logits, k=min(2, num_classes), dim=1)
    pred = top2_idx[:, 0]
    top1 = top2_vals[:, 0]
    top2 = top2_vals[:, 1] if num_classes > 1 else torch.full_like(top1, fill_value=-1e9)
    old_bias = model.classifier.bias.detach().clone()
    new_bias = old_bias.clone()
    deltas = []
    for cls in range(num_classes):
        other_max = torch.where(pred == cls, top2, top1)
        cls_margin = logits[:, cls] - other_max
        pos_vals = cls_margin[pred == cls]
        neg_vals = cls_margin[pred != cls]
        if pos_vals.numel() < min_region or neg_vals.numel() < min_region:
            continue
        pos_sel = torch.topk(pos_vals, k=min(quota, pos_vals.numel()), largest=False).values
        neg_sel = torch.topk(neg_vals, k=min(quota, neg_vals.numel()), largest=True).values
        mu_pos = pos_sel.mean(); mu_neg = neg_sel.mean()
        delta = -0.5 * (mu_pos + mu_neg)
        delta = torch.clamp(delta * step_size, min=-max_bias_shift, max=max_bias_shift)
        if torch.isfinite(delta):
            deltas.append(float(delta.item()))
            new_bias[cls] = new_bias[cls] + delta
    if source_anchor > 0.0:
        new_bias = (1.0 - source_anchor) * new_bias + source_anchor * source_bias.to(new_bias.device)
    model.classifier.bias.data.copy_(new_bias.to(model.classifier.bias.device))
    return {'num_updated_classes': int(len(deltas)), 'mean_abs_bias_shift': float(np.mean(np.abs(deltas))) if deltas else 0.0}


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'pht-mm-da')
    data_root = os.environ.get('DA_BDDA_ROOT', DATA_ROOT_DEFAULT)
    model_root = os.environ.get('DA_VILT_MODEL_ROOT', MODEL_ROOT_DEFAULT)
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '5'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    batch_size = int(os.environ.get('DA_BATCH_SIZE', '16'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '4'))
    train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '1024'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '512'))
    clear_guard_samples = int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', str(max(512, eval_samples))))
    clear_guard_max_drop = float(os.environ.get('DA_CLEAR_GUARD_MAX_DROP', '0.02'))
    region_frac = float(os.environ.get('DA_PHT_REGION_FRAC', '0.02'))
    min_region = int(os.environ.get('DA_PHT_MIN_REGION', '8'))
    max_bias_shift = float(os.environ.get('DA_PHT_MAX_BIAS_SHIFT', '0.25'))
    step_size = float(os.environ.get('DA_PHT_STEP_SIZE', '1.0'))
    source_anchor = float(os.environ.get('DA_PHT_SOURCE_ANCHOR', '0.0'))

    runtime = prepare_common_runtime(batch_size, workers, eval_samples, clear_guard_samples, 0, 0, False, data_root, model_root, source_ckpt, device)
    model = runtime['model']
    clear_guard_loader = runtime['clear_guard_loader']
    processor = runtime['processor']
    if model.classifier.bias is None:
        raise ValueError('Loaded classifier does not expose bias; cannot run PHT baseline.')
    source_bias = model.classifier.bias.detach().clone().cpu()
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    for rid, domain in enumerate(get_stream_domains(num_cycles, windows_per_domain, DOMAINS)):
        domain_name = f'BDD-A-{domain}'
        train_loader, _ = build_loader(data_root, f'{domain}.jsonl', train_samples, batch_size, workers, 1000 + rid, processor, False)
        eval_loader, _ = build_loader(data_root, f'{domain}.jsonl', eval_samples, batch_size, workers, 2000 + rid, processor, False)
        before_acc = evaluate_accuracy(model, eval_loader, device)
        clear_before_acc = evaluate_accuracy(model, clear_guard_loader, device)
        pre_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': 'PHT', 'adapt_iter': 0, 'robust_risk': 0.0, 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_acc': float(before_acc), 'iter_clear_after_acc': float(clear_before_acc), 'rollback': 0})
        t0 = time.time(); monitor.start()
        info = _pht_move_bias(model, train_loader, device, source_bias, region_frac, min_region, max_bias_shift, step_size, source_anchor)
        after_acc = evaluate_accuracy(model, eval_loader, device)
        clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
        rollback = 0
        if clear_after_acc < clear_before_acc - clear_guard_max_drop:
            model.load_state_dict(pre_state, strict=False)
            after_acc = evaluate_accuracy(model, eval_loader, device)
            clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
            rollback = 1
        monitor.stop(); elapsed = time.time() - t0
        iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': 'PHT', 'adapt_iter': 1, 'robust_risk': 0.0, 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_acc': float(after_acc), 'iter_clear_after_acc': float(clear_after_acc), 'rollback': rollback})
        row = {'round': rid, 'target_domain': domain_name, 'action': 'PHT', 'action_steps': 1, 'severity': 0.0, 'risk_mean': 0.0, 'uncertainty': 0.0, 'risk_score': 0.0, 'novelty': 0.0, 'robust_risk': 0.0, 'before_acc': float(before_acc), 'after_acc': float(after_acc), 'delta_acc': float(after_acc - before_acc), 'clear_before_acc': float(clear_before_acc), 'clear_after_acc': float(clear_after_acc), 'rollback': rollback, 'retraining_time_s': float(elapsed), **info, **monitor.summarize()}
        history.append(row)
        logger.info(f'[round={rid}] {domain_name} action=PHT acc={before_acc:.4f}->{after_acc:.4f}')
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, num_cycles, windows_per_domain, 1))
    summary = finalize_summary(history, iteration_history, num_cycles, windows_per_domain, 1)
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
