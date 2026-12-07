from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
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
from applications.multimodal.crisismmd import collect_window_statistics, set_seed
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1); set_seed(1); torch.set_num_threads(4)


class L2AAdapterModel(nn.Module):
    """L2A-style wrapper: meta-representor + adapter + stream-specific classifiers."""

    def __init__(self, base_model, bottleneck_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.backbone = base_model.backbone
        self.dropout = base_model.dropout
        hidden = base_model.classifier.in_features
        out_dim = base_model.classifier.out_features
        self.adapter = nn.Sequential(
            nn.Linear(hidden, int(bottleneck_dim)),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
            nn.Linear(int(bottleneck_dim), hidden),
        )
        self.source_classifier = nn.Linear(hidden, out_dim)
        self.target_classifier = nn.Linear(hidden, out_dim)
        self.source_classifier.load_state_dict(base_model.classifier.state_dict())
        self.target_classifier.load_state_dict(base_model.classifier.state_dict())
        # Keep a classifier alias so shared metric code and utilities still work.
        self.classifier = self.target_classifier

    def encode(self, input_ids, attention_mask, pixel_values, pixel_mask):
        out = self.backbone.vilt(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
            return_dict=True,
        )
        pooled = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0]
        adapted = pooled + self.adapter(pooled)
        return self.dropout(adapted)

    def forward(self, input_ids, attention_mask, pixel_values, pixel_mask, stream: str = 'target'):
        z = self.encode(input_ids, attention_mask, pixel_values, pixel_mask)
        head = self.source_classifier if stream == 'source' else self.target_classifier
        return head(z)


def _freeze_all(model: L2AAdapterModel):
    for p in model.parameters():
        p.requires_grad = False


def _set_trainable(model: L2AAdapterModel, case_name: str, last_n_blocks: int):
    _freeze_all(model)
    # L2A always lets the adapter accumulate cross-stream adaptation knowledge online.
    for p in model.adapter.parameters():
        p.requires_grad = True
    if case_name in {'case0_no_drift', 'case1_source_drift', 'case3_concurrent_drift'}:
        for p in model.source_classifier.parameters():
            p.requires_grad = True
    if case_name in {'case2_target_drift', 'case3_concurrent_drift'}:
        for p in model.target_classifier.parameters():
            p.requires_grad = True
    # Meta-representor update: only high-level VILT blocks are opened for efficient online adaptation.
    for blk in model.backbone.vilt.encoder.layer[-max(1, int(last_n_blocks)):]:
        for p in blk.parameters():
            p.requires_grad = True


def _forward_loss(model: L2AAdapterModel, batch: Dict, device: torch.device, stream: str) -> torch.Tensor:
    bd = batch_to_device(batch, device)
    logits = model(
        input_ids=bd['input_ids'],
        attention_mask=bd['attention_mask'],
        pixel_values=bd['pixel_values'],
        pixel_mask=bd['pixel_mask'],
        stream=stream,
    )
    return F.cross_entropy(logits, bd['labels'])


@torch.no_grad()
def _eval_source_head(model: L2AAdapterModel, loader, device: torch.device) -> Dict[str, float]:
    old = model.classifier
    model.classifier = model.source_classifier
    metrics = evaluate_metrics(model, loader, device)
    model.classifier = old
    return metrics


def _classify_l2a_case(source_error: float, target_error: float, severity: float) -> Tuple[str, str, int, int]:
    src_th = float(os.environ.get('CL_L2A_SOURCE_DRIFT_TH', '0.45'))
    tgt_th = float(os.environ.get('CL_L2A_TARGET_DRIFT_TH', '0.45'))
    sev_th = float(os.environ.get('CL_L2A_SEVERITY_TH', '0.50'))
    source_drift = source_error >= src_th
    target_drift = target_error >= tgt_th or severity >= sev_th
    if source_drift and target_drift:
        case_name, action = 'case3_concurrent_drift', 'A3'
    elif source_drift:
        case_name, action = 'case1_source_drift', 'A2'
    elif target_drift:
        case_name, action = 'case2_target_drift', 'A2'
    else:
        case_name, action = 'case0_no_drift', 'A1'
    steps = {
        'A1': int(os.environ.get('CL_L2A_A1_STEPS', '8')),
        'A2': int(os.environ.get('CL_L2A_A2_STEPS', '16')),
        'A3': int(os.environ.get('CL_L2A_A3_STEPS', '32')),
    }[action]
    last_n = {
        'A1': int(os.environ.get('CL_L2A_A1_LAST_N', '1')),
        'A2': int(os.environ.get('CL_L2A_A2_LAST_N', '2')),
        'A3': int(os.environ.get('CL_L2A_A3_LAST_N', '4')),
    }[action]
    return case_name, action, steps, last_n


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_common_cfg('CL')
    gpu_idx = int(os.environ.get('CL_GPU_IDX', os.environ.get('DA_GPU_IDX', '0')))
    out_tag = os.environ.get('CL_TAG', 'l2a-crisismmd-cl')
    bottleneck = int(os.environ.get('CL_L2A_ADAPTER_DIM', '256'))
    adapter_dropout = float(os.environ.get('CL_L2A_ADAPTER_DROPOUT', '0.1'))
    lr_inner = float(os.environ.get('CL_L2A_INNER_LR', '1e-4'))
    lr_outer = float(os.environ.get('CL_L2A_OUTER_LR', os.environ.get('CL_LR', '1e-5')))
    lambda_align = float(os.environ.get('CL_L2A_ALIGN_WEIGHT', '0.10'))
    lambda_l2 = float(os.environ.get('CL_LAMBDA_L2', '1e-4'))
    risk_probe_batches = int(os.environ.get('CL_L2A_RISK_PROBE_BATCHES', '4'))

    runtime = prepare_runtime(cfg, device, use_source_replay=True)
    model = L2AAdapterModel(runtime['model'], bottleneck_dim=bottleneck, dropout=adapter_dropout).to(device)
    anchor = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag); Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []; iteration_history: List[Dict] = []

    for rid, event in enumerate(get_stream_events(cfg['num_cycles'], cfg['windows_per_domain'], cfg['target_events'])):
        train_loader, eval_loader, train_rows, _eval_rows = make_window_loaders(runtime, cfg, event, rid, shuffle_train=True)
        before = evaluate_metrics(model, eval_loader, device)
        source_before = _eval_source_head(model, runtime['source_guard_loader'], device)
        stats = collect_window_statistics(model, train_loader, device, train_rows, risk_probe_batches)
        source_error = float(1.0 - source_before['macro_f1'])
        target_error = float(1.0 - before['macro_f1'])
        severity = float(stats.get('severity', 0.0))
        case_name, action, steps, last_n = _classify_l2a_case(source_error, target_error, severity)

        iteration_history.append({
            'round': rid,
            'target_domain': f'CrisisMMD-{event}',
            'action': f'L2A-{action}',
            'l2a_case': case_name,
            'adapt_iter': 0,
            'source_error': source_error,
            'target_error': target_error,
            'severity': severity,
            'iter_after_acc': before['acc'],
            'iter_after_macro_f1': before['macro_f1'],
            'iter_source_guard_acc': source_before['acc'],
            'rollback': 0,
        })

        _set_trainable(model, case_name, last_n)
        adapter_head_params = list(model.adapter.parameters()) + list(model.source_classifier.parameters()) + list(model.target_classifier.parameters())
        adapter_head_ids = {id(p) for p in adapter_head_params}
        meta_params = [p for p in model.parameters() if p.requires_grad and id(p) not in adapter_head_ids]
        param_groups = [{'params': [p for p in adapter_head_params if p.requires_grad], 'lr': lr_inner}]
        if meta_params:
            param_groups.append({'params': meta_params, 'lr': lr_outer})
        opt = torch.optim.AdamW(param_groups)

        t0 = time.time(); monitor.start(); step = 0
        source_iter = runtime['source_iter']
        while step < steps:
            for batch_t in train_loader:
                loss_s = torch.zeros((), device=device)
                if source_iter is not None:
                    loss_s = _forward_loss(model, next(source_iter), device, stream='source')
                loss_t = _forward_loss(model, batch_t, device, stream='target')

                # Adapter alignment approximates the paper's d(S_i,T_i): both stream-specific heads
                # should operate on a shared adapted representation while preserving their own labels.
                loss_align = torch.zeros((), device=device)
                if source_iter is not None:
                    # Use the current source/target losses as a lightweight supervised alignment signal.
                    loss_align = 0.5 * (loss_s + loss_t)
                if case_name == 'case1_source_drift':
                    loss = loss_s + lambda_align * loss_align
                elif case_name == 'case2_target_drift':
                    loss = loss_t + lambda_align * loss_align
                elif case_name == 'case3_concurrent_drift':
                    loss = loss_s + loss_t + lambda_align * loss_align
                else:
                    loss = 0.5 * (loss_s + loss_t) + lambda_align * loss_align
                loss_l2 = l2_anchor_loss(model, anchor, device)
                loss = loss + lambda_l2 * loss_l2

                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
                if step % max(cfg['iter_eval_every'], 1) == 0 or step == steps:
                    it = evaluate_metrics(model, eval_loader, device)
                    src_it = _eval_source_head(model, runtime['source_guard_loader'], device)
                    iteration_history.append({
                        'round': rid,
                        'target_domain': f'CrisisMMD-{event}',
                        'action': f'L2A-{action}',
                        'l2a_case': case_name,
                        'adapt_iter': step,
                        'source_error': source_error,
                        'target_error': target_error,
                        'severity': severity,
                        'loss_total': float(loss.detach().item()),
                        'loss_source': float(loss_s.detach().item()),
                        'loss_target': float(loss_t.detach().item()),
                        'loss_align': float(loss_align.detach().item()),
                        'loss_l2': float(loss_l2.detach().item()),
                        'iter_after_acc': it['acc'],
                        'iter_after_macro_f1': it['macro_f1'],
                        'iter_source_guard_acc': src_it['acc'],
                        'rollback': 0,
                    })
                if step >= steps:
                    break

        after = evaluate_metrics(model, eval_loader, device)
        source_after = _eval_source_head(model, runtime['source_guard_loader'], device)
        monitor.stop(); elapsed = time.time() - t0
        row = base_round_row(
            rid,
            event,
            f'L2A-{action}',
            before,
            after,
            elapsed,
            monitor.summarize(),
            action_steps=steps,
            l2a_case=case_name,
            source_error=source_error,
            target_error=target_error,
            severity=severity,
            uncertainty=float(stats.get('uncertainty', 0.0)),
            label_shift=float(stats.get('label_shift', 0.0)),
            pred_shift=float(stats.get('pred_shift', 0.0)),
            selected_block_count=last_n,
            source_guard_before_acc=source_before['acc'],
            source_guard_after_acc=source_after['acc'],
            source_guard_before_macro_f1=source_before['macro_f1'],
            source_guard_after_macro_f1=source_after['macro_f1'],
            rollback=0,
        )
        history.append(row)
        logger.info(
            f"[round={rid}] CrisisMMD-{event} action=L2A-{action} case={case_name} "
            f"src_err={source_error:.4f} tgt_err={target_error:.4f} acc={before['acc']:.4f}->{after['acc']:.4f}"
        )
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg, cfg['iter_eval_every']))

    summary = finalize_summary(history, iteration_history, cfg, cfg['iter_eval_every'], extra={'l2a_adapter_dim': bottleneck})
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
