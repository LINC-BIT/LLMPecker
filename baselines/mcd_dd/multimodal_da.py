from __future__ import annotations

import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List

import torch
import torch.nn.functional as F

from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.multimodal.da_baselines import (
    batch_to_device,
    build_loader,
    finalize_summary,
    forward_backbone,
    get_stream_domains,
    l2_anchor_loss,
    prepare_common_runtime,
    save_standard_outputs,
)
from applications.multimodal.driver_attention import DATA_ROOT_DEFAULT, DOMAINS, MODEL_ROOT_DEFAULT, SOURCE_CKPT_DEFAULT, evaluate_accuracy, set_seed
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
set_seed(1)
torch.set_num_threads(4)


@torch.no_grad()
def _window_centroid(model, loader, device: torch.device, max_batches: int):
    feats = []
    for bid, batch in enumerate(loader):
        _, pooled, _ = forward_backbone(model, batch, device)
        feats.append(pooled.detach().cpu())
        if bid + 1 >= max_batches:
            break
    if not feats:
        return torch.zeros((1, model.classifier.in_features))
    x = torch.cat(feats, dim=0)
    return x.mean(dim=0, keepdim=True)


def _set_trainable_last_n(model, last_n_blocks: int):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    for blk in model.backbone.vilt.encoder.layer[-max(1, int(last_n_blocks)):]:
        for p in blk.parameters():
            p.requires_grad = True


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'mcddd-mm-da')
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
    lr = float(os.environ.get('DA_LR', '1e-5'))
    source_replay_samples = int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '1024'))
    source_replay_batch = int(os.environ.get('DA_SOURCE_REPLAY_BATCH', '16'))
    num_steps = int(os.environ.get('DA_MCDDD_STEPS', os.environ.get('DA_A2_STEPS', '16')))
    lambda_src = float(os.environ.get('DA_LAMBDA_SRC', '0.5'))
    lambda_l2 = float(os.environ.get('DA_LAMBDA_L2', '1e-4'))
    pseudo_thresh = float(os.environ.get('DA_PSEUDO_THRESH', '0.70'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '4'))
    feature_batches = int(os.environ.get('DA_MCDDD_FEATURE_BATCHES', '4'))
    history_windows = int(os.environ.get('DA_MCDDD_HISTORY_WINDOWS', '3'))
    trigger_th = float(os.environ.get('DA_MCDDD_TRIGGER_TH', '0.35'))
    last_n_blocks = int(os.environ.get('DA_MCDDD_LAST_N', '2'))

    runtime = prepare_common_runtime(batch_size, workers, eval_samples, clear_guard_samples, source_replay_samples, source_replay_batch, True, data_root, model_root, source_ckpt, device)
    model = runtime['model']
    clear_guard_loader = runtime['clear_guard_loader']
    source_iter = runtime['source_iter']
    processor = runtime['processor']
    anchor_params = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    feature_history: Deque[torch.Tensor] = deque(maxlen=history_windows)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    for rid, domain in enumerate(get_stream_domains(num_cycles, windows_per_domain, DOMAINS)):
        domain_name = f'BDD-A-{domain}'
        train_loader, _ = build_loader(data_root, f'{domain}.jsonl', train_samples, batch_size, workers, 1000 + rid, processor, True)
        eval_loader, _ = build_loader(data_root, f'{domain}.jsonl', eval_samples, batch_size, workers, 2000 + rid, processor, False)
        before_acc = evaluate_accuracy(model, eval_loader, device)
        clear_before_acc = evaluate_accuracy(model, clear_guard_loader, device)
        pre_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        centroid = _window_centroid(model, train_loader, device, feature_batches)
        discrepancy = 0.0
        if len(feature_history) > 0:
            discrepancy = max(float(torch.norm(centroid - hist, dim=1).mean().item()) for hist in feature_history)
        feature_history.append(centroid)
        trigger = discrepancy > trigger_th and len(feature_history) >= history_windows
        iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': 'MCD-DD', 'adapt_iter': 0, 'robust_risk': float(discrepancy), 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_acc': float(before_acc), 'iter_clear_after_acc': float(clear_before_acc), 'rollback': 0})
        _set_trainable_last_n(model, last_n_blocks)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr) if trigger and params else None
        t0 = time.time(); monitor.start(); step = 0
        while opt is not None and step < num_steps:
            for batch_t in train_loader:
                batch_s = next(source_iter)
                bt = batch_to_device(batch_t, device)
                bs = batch_to_device(batch_s, device)
                logits_t, _, _ = forward_backbone(model, bt, device)
                probs = torch.softmax(logits_t, dim=1)
                conf, pseudo = probs.max(dim=1)
                mask = conf > pseudo_thresh
                loss_t = F.cross_entropy(logits_t[mask], pseudo[mask]) if mask.any() else logits_t.sum() * 0.0
                logits_s, _, _ = forward_backbone(model, bs, device)
                loss_src = F.cross_entropy(logits_s, bs['labels'])
                loss_l2 = l2_anchor_loss(model, anchor_params, device)
                loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
                if step % max(iter_eval_every, 1) == 0 or step == num_steps:
                    iter_after_acc = evaluate_accuracy(model, eval_loader, device)
                    iter_clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
                    iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': 'MCD-DD', 'adapt_iter': int(step), 'robust_risk': float(discrepancy), 'loss_total': float(loss.detach().item()), 'loss_t': float(loss_t.detach().item()), 'loss_src': float(loss_src.detach().item()), 'loss_l2': float(loss_l2.detach().item()), 'iter_after_acc': float(iter_after_acc), 'iter_clear_after_acc': float(iter_clear_after_acc), 'rollback': 0})
                if step >= num_steps:
                    break
        after_acc = evaluate_accuracy(model, eval_loader, device)
        clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
        rollback = 0
        if clear_after_acc < clear_before_acc - clear_guard_max_drop:
            model.load_state_dict(pre_state, strict=False)
            after_acc = evaluate_accuracy(model, eval_loader, device)
            clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
            rollback = 1
        monitor.stop(); elapsed = time.time() - t0
        row = {'round': rid, 'target_domain': domain_name, 'action': 'MCD-DD', 'action_steps': num_steps if trigger else 0, 'severity': 0.0, 'risk_mean': 0.0, 'uncertainty': 0.0, 'risk_score': float(discrepancy), 'novelty': 0.0, 'robust_risk': float(discrepancy), 'trigger': int(trigger), 'before_acc': float(before_acc), 'after_acc': float(after_acc), 'delta_acc': float(after_acc - before_acc), 'clear_before_acc': float(clear_before_acc), 'clear_after_acc': float(clear_after_acc), 'rollback': rollback, 'retraining_time_s': float(elapsed), **monitor.summarize()}
        history.append(row)
        logger.info(f'[round={rid}] {domain_name} action=MCD-DD trigger={int(trigger)} acc={before_acc:.4f}->{after_acc:.4f}')
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, num_cycles, windows_per_domain, iter_eval_every))
    summary = finalize_summary(history, iteration_history, num_cycles, windows_per_domain, iter_eval_every)
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
