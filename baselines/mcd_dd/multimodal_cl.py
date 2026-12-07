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
from applications.multimodal.cl_baselines import (
    base_round_row,
    batch_to_device,
    evaluate_metrics,
    finalize_summary,
    get_common_cfg,
    get_stream_events,
    l2_anchor_loss,
    make_window_loaders,
    prepare_runtime,
    save_standard_outputs,
)
from applications.multimodal.crisismmd import set_seed
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1); set_seed(1); torch.set_num_threads(4)


@torch.no_grad()
def _window_centroid(model, loader, device: torch.device, max_batches: int) -> torch.Tensor:
    feats = []
    model.eval()
    for bid, batch in enumerate(loader):
        bd = batch_to_device(batch, device)
        out = model.backbone.vilt(
            input_ids=bd['input_ids'],
            attention_mask=bd['attention_mask'],
            pixel_values=bd['pixel_values'],
            pixel_mask=bd['pixel_mask'],
            return_dict=True,
        )
        pooled = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0]
        feats.append(pooled.detach().cpu())
        if bid + 1 >= max_batches:
            break
    if not feats:
        return torch.zeros((1, model.classifier.in_features))
    return torch.cat(feats, dim=0).mean(dim=0, keepdim=True)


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
    cfg = get_common_cfg('CL')
    gpu_idx = int(os.environ.get('CL_GPU_IDX', os.environ.get('DA_GPU_IDX', '0')))
    out_tag = os.environ.get('CL_TAG', 'mcddd-crisismmd-cl')
    lr = float(os.environ.get('CL_MCDDD_LR', os.environ.get('CL_LR', '1e-5')))
    steps = int(os.environ.get('CL_MCDDD_STEPS', os.environ.get('CL_A2_STEPS', '16')))
    lambda_src = float(os.environ.get('CL_LAMBDA_SRC', '0.35'))
    lambda_l2 = float(os.environ.get('CL_LAMBDA_L2', '1e-4'))
    feature_batches = int(os.environ.get('CL_MCDDD_FEATURE_BATCHES', '4'))
    history_windows = int(os.environ.get('CL_MCDDD_HISTORY_WINDOWS', '3'))
    trigger_th = float(os.environ.get('CL_MCDDD_TRIGGER_TH', '0.35'))
    last_n_blocks = int(os.environ.get('CL_MCDDD_LAST_N', '2'))
    runtime = prepare_runtime(cfg, device, use_source_replay=True)
    model = runtime['model']
    anchor = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    feature_history: Deque[torch.Tensor] = deque(maxlen=history_windows)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag); Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []; iteration_history: List[Dict] = []

    for rid, event in enumerate(get_stream_events(cfg['num_cycles'], cfg['windows_per_domain'], cfg['target_events'])):
        train_loader, eval_loader, _train_rows, _eval_rows = make_window_loaders(runtime, cfg, event, rid, shuffle_train=True)
        before = evaluate_metrics(model, eval_loader, device)
        centroid = _window_centroid(model, train_loader, device, feature_batches)
        discrepancy = 0.0
        if feature_history:
            discrepancy = max(float(torch.norm(centroid - h, dim=1).mean().item()) for h in feature_history)
        feature_history.append(centroid)
        trigger = discrepancy > trigger_th and len(feature_history) >= history_windows
        iteration_history.append({'round': rid, 'target_domain': f'CrisisMMD-{event}', 'action': 'MCD-DD', 'adapt_iter': 0, 'robust_risk': discrepancy, 'mcd_score': discrepancy, 'drift_detected': int(trigger), 'iter_after_acc': before['acc'], 'iter_after_macro_f1': before['macro_f1'], 'rollback': 0})

        t0 = time.time(); monitor.start(); step = 0
        if trigger:
            _set_trainable_last_n(model, last_n_blocks)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
            while step < steps:
                for batch_t in train_loader:
                    bt = batch_to_device(batch_t, device)
                    logits_t = model(input_ids=bt['input_ids'], attention_mask=bt['attention_mask'], pixel_values=bt['pixel_values'], pixel_mask=bt['pixel_mask'])
                    loss_t = F.cross_entropy(logits_t, bt['labels'])
                    loss_src = torch.zeros((), device=device)
                    if runtime['source_iter'] is not None and lambda_src > 0:
                        bs = batch_to_device(next(runtime['source_iter']), device)
                        logits_s = model(input_ids=bs['input_ids'], attention_mask=bs['attention_mask'], pixel_values=bs['pixel_values'], pixel_mask=bs['pixel_mask'])
                        loss_src = F.cross_entropy(logits_s, bs['labels'])
                    loss_l2 = l2_anchor_loss(model, anchor, device)
                    loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
                    if step % max(cfg['iter_eval_every'], 1) == 0 or step == steps:
                        it = evaluate_metrics(model, eval_loader, device)
                        iteration_history.append({'round': rid, 'target_domain': f'CrisisMMD-{event}', 'action': 'MCD-DD', 'adapt_iter': step, 'robust_risk': discrepancy, 'mcd_score': discrepancy, 'drift_detected': int(trigger), 'loss_total': float(loss.detach().item()), 'loss_t': float(loss_t.detach().item()), 'loss_src': float(loss_src.detach().item()), 'loss_l2': float(loss_l2.detach().item()), 'iter_after_acc': it['acc'], 'iter_after_macro_f1': it['macro_f1'], 'rollback': 0})
                    if step >= steps:
                        break
        after = evaluate_metrics(model, eval_loader, device)
        guard = evaluate_metrics(model, runtime['source_guard_loader'], device)
        monitor.stop(); elapsed = time.time() - t0
        row = base_round_row(rid, event, 'MCD-DD', before, after, elapsed, monitor.summarize(), action_steps=steps if trigger else 0, trigger=int(trigger), drift_detected=int(trigger), mcd_score=discrepancy, risk_score=discrepancy, robust_risk=discrepancy, source_guard_after_acc=guard['acc'], rollback=0)
        history.append(row)
        logger.info(f"[round={rid}] CrisisMMD-{event} action=MCD-DD trigger={int(trigger)} score={discrepancy:.4f} acc={before['acc']:.4f}->{after['acc']:.4f}")
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg, cfg['iter_eval_every']))
    summary = finalize_summary(history, iteration_history, cfg, cfg['iter_eval_every'])
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
