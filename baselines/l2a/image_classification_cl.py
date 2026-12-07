from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.image_classification.cl_baselines import (
    base_round_row,
    finalize_summary,
    get_common_cfg,
    l2_anchor_loss,
    make_window_loaders,
    prepare_runtime,
    save_standard_outputs,
)

set_random_seed(1)
torch.set_num_threads(4)


class L2AAdapterModel(nn.Module):
    def __init__(self, base_model, bottleneck_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.vit = base_model.vit
        hidden = base_model.classifier.in_features
        out_dim = base_model.classifier.out_features
        self.dropout = nn.Dropout(float(dropout))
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
        self.classifier = self.target_classifier

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        out = self.vit(pixel_values=x)
        pooled = out.last_hidden_state[:, 0, :]
        return self.dropout(pooled + self.adapter(pooled))

    def forward(self, x: torch.Tensor, stream: str = 'target') -> torch.Tensor:
        z = self.encode(x)
        head = self.source_classifier if stream == 'source' else self.target_classifier
        return head(z)


def _freeze_all(model: L2AAdapterModel):
    for p in model.parameters():
        p.requires_grad = False


def _set_trainable(model: L2AAdapterModel, case_name: str, last_n_blocks: int):
    _freeze_all(model)
    for p in model.adapter.parameters():
        p.requires_grad = True
    if case_name in {'case0_no_drift', 'case1_source_drift', 'case3_concurrent_drift'}:
        for p in model.source_classifier.parameters():
            p.requires_grad = True
    if case_name in {'case0_no_drift', 'case2_target_drift', 'case3_concurrent_drift'}:
        for p in model.target_classifier.parameters():
            p.requires_grad = True
    for blk in model.vit.encoder.layer[-max(1, int(last_n_blocks)) :]:
        for p in blk.parameters():
            p.requires_grad = True


@torch.no_grad()
def _eval_stream(model: L2AAdapterModel, loader, device: torch.device, stream: str) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    conf_sum = 0.0
    pred_hist = None
    label_hist = None
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x, stream=stream)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
        conf_sum += conf.sum().item()
        c = logits.shape[1]
        if pred_hist is None:
            pred_hist = torch.zeros(c, dtype=torch.float32)
            label_hist = torch.zeros(c, dtype=torch.float32)
        pred_hist += torch.bincount(pred.detach().cpu(), minlength=c).float()
        label_hist += torch.bincount(y.detach().cpu(), minlength=c).float()
    acc = float(correct / max(total, 1))
    mean_conf = float(conf_sum / max(total, 1))
    pred_hist = pred_hist / pred_hist.sum().clamp_min(1.0)
    label_hist = label_hist / label_hist.sum().clamp_min(1.0)
    denom = torch.log(torch.tensor(float(len(pred_hist))))
    pred_entropy = float((-(pred_hist * pred_hist.clamp_min(1e-8).log()).sum() / denom).item())
    label_entropy = float((-(label_hist * label_hist.clamp_min(1e-8).log()).sum() / denom).item())
    return {
        'acc': acc,
        'uncertainty': float(1.0 - mean_conf),
        'pred_shift': pred_entropy,
        'label_shift': label_entropy,
        'severity': float(0.5 * (1.0 - acc) + 0.5 * (1.0 - mean_conf)),
    }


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
    cfg = get_common_cfg()
    cfg['workers'] = int(os.environ.get('CL_L2A_NUM_WORKERS', os.environ.get('CL_BASELINE_NUM_WORKERS', '0')))
    cfg['out_tag'] = os.environ.get('CL_TAG', 'l2a-cl')
    bottleneck = int(os.environ.get('CL_L2A_ADAPTER_DIM', '256'))
    adapter_dropout = float(os.environ.get('CL_L2A_ADAPTER_DROPOUT', '0.1'))
    lr_inner = float(os.environ.get('CL_L2A_INNER_LR', '1e-4'))
    lr_outer = float(os.environ.get('CL_L2A_OUTER_LR', os.environ.get('CL_LR', '1e-5')))
    lambda_align = float(os.environ.get('CL_L2A_ALIGN_WEIGHT', '0.10'))
    lambda_l2 = float(os.environ.get('CL_LAMBDA_L2', '1e-4'))

    runtime = prepare_runtime(cfg, device, use_source_replay=True, caller_file=__file__)
    model = L2AAdapterModel(runtime['model'], bottleneck_dim=bottleneck, dropout=adapter_dropout).to(device)
    anchor = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    monitor = runtime['monitor']
    log_dir = runtime['log_dir']
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    for rid, task_name in enumerate(runtime['stream_tasks']):
        train_loader, eval_loader = make_window_loaders(cfg, task_name, rid)
        before = _eval_stream(model, eval_loader, device, stream='target')
        source_before = _eval_stream(model, runtime['source_guard_loader'], device, stream='source')
        source_error = float(1.0 - source_before['acc'])
        target_error = float(1.0 - before['acc'])
        severity = float(before['severity'])
        case_name, action, steps, last_n = _classify_l2a_case(source_error, target_error, severity)

        iteration_history.append({
            'round': rid,
            'target_domain': 'GTSRB-%s' % task_name,
            'action': 'L2A-%s' % action,
            'l2a_case': case_name,
            'adapt_iter': 0,
            'source_error': source_error,
            'target_error': target_error,
            'severity': severity,
            'iter_after_acc': before['acc'],
            'iter_clear_after_acc': source_before['acc'],
            'rollback': 0,
        })

        _set_trainable(model, case_name, last_n)
        adapter_head_params = list(model.adapter.parameters()) + list(model.source_classifier.parameters()) + list(model.target_classifier.parameters())
        adapter_head_ids = set([id(p) for p in adapter_head_params])
        meta_params = [p for p in model.parameters() if p.requires_grad and id(p) not in adapter_head_ids]
        param_groups = [{'params': [p for p in adapter_head_params if p.requires_grad], 'lr': lr_inner}]
        if meta_params:
            param_groups.append({'params': meta_params, 'lr': lr_outer})
        opt = torch.optim.AdamW(param_groups)

        t0 = time.time()
        monitor.start()
        step = 0
        while step < steps:
            for xt, yt in train_loader:
                xt = xt.to(device, non_blocking=True)
                yt = yt.to(device, non_blocking=True)
                loss_t = F.cross_entropy(model(xt, stream='target'), yt)
                loss_s = torch.zeros((), device=device)
                if runtime['source_iter'] is not None:
                    xs, ys = next(runtime['source_iter'])
                    xs = xs.to(device, non_blocking=True)
                    ys = ys.to(device, non_blocking=True)
                    loss_s = F.cross_entropy(model(xs, stream='source'), ys)
                loss_align = 0.5 * (loss_s + loss_t) if runtime['source_iter'] is not None else torch.zeros((), device=device)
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
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                step += 1
                if step % max(cfg['iter_eval_every'], 1) == 0 or step == steps:
                    it = _eval_stream(model, eval_loader, device, stream='target')
                    src_it = _eval_stream(model, runtime['source_guard_loader'], device, stream='source')
                    iteration_history.append({
                        'round': rid,
                        'target_domain': 'GTSRB-%s' % task_name,
                        'action': 'L2A-%s' % action,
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
                        'iter_clear_after_acc': src_it['acc'],
                        'rollback': 0,
                    })
                if step >= steps:
                    break

        after = _eval_stream(model, eval_loader, device, stream='target')
        source_after = _eval_stream(model, runtime['source_guard_loader'], device, stream='source')
        monitor.stop()
        elapsed = time.time() - t0
        row = base_round_row(
            rid,
            task_name,
            'L2A-%s' % action,
            before['acc'],
            after['acc'],
            elapsed,
            monitor.summarize(),
            action_steps=steps,
            clear_before_acc=source_before['acc'],
            clear_after_acc=source_after['acc'],
            l2a_case=case_name,
            source_error=source_error,
            target_error=target_error,
            severity=severity,
            uncertainty=before['uncertainty'],
            label_shift=before['label_shift'],
            pred_shift=before['pred_shift'],
            selected_block_count=last_n,
            rollback=0,
        )
        history.append(row)
        logger.info('[round=%d] GTSRB-%s action=L2A-%s case=%s src_err=%.4f tgt_err=%.4f acc=%.4f->%.4f' % (rid, task_name, action, case_name, source_error, target_error, before['acc'], after['acc']))
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg))

    summary = finalize_summary(history, iteration_history, cfg, extra={'l2a_adapter_dim': bottleneck})
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.')
    print('log_dir=%s' % log_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

