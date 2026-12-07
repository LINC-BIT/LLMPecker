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
from applications.multimodal.cl_baselines import base_round_row, batch_to_device, evaluate_metrics, finalize_summary, get_common_cfg, get_stream_events, l2_anchor_loss, make_window_loaders, prepare_runtime, save_standard_outputs
from applications.multimodal.crisismmd import set_seed
from applications.multimodal.ddg_da_support import DDGRepresentationEncoder, encode_window_concept, random_drift_augment_batch, stack_history_concepts
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1); set_seed(1); torch.set_num_threads(4)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_common_cfg('CL')
    gpu_idx = int(os.environ.get('CL_GPU_IDX', os.environ.get('DA_GPU_IDX', '0')))
    out_tag = os.environ.get('CL_TAG', 'ddg-da-crisismmd-cl')
    lr = float(os.environ.get('CL_DDG_LR', os.environ.get('CL_LR', '1e-5')))
    lambda_src = float(os.environ.get('CL_LAMBDA_SRC', '0.20'))
    lambda_l2 = float(os.environ.get('CL_LAMBDA_L2', '1e-4'))
    history_windows = int(os.environ.get('CL_DDG_HISTORY_WINDOWS', '3'))
    concept_dim = int(os.environ.get('CL_DDG_CONCEPT_DIM', '128'))
    hidden_dim = int(os.environ.get('CL_DDG_HIDDEN_DIM', '256'))
    ddg_steps = int(os.environ.get('CL_DDG_STEPS', os.environ.get('CL_A2_STEPS', '16')))
    max_batches = int(os.environ.get('CL_DDG_MAX_BATCHES', '4'))
    last_n_blocks = int(os.environ.get('CL_DDG_LAST_N', '2'))
    runtime = prepare_runtime(cfg, device, use_source_replay=True)
    model = runtime['model']
    anchor = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    encoder = DDGRepresentationEncoder(model.classifier.in_features + model.classifier.out_features, concept_dim, hidden_dim).to(device)
    concepts: Deque[torch.Tensor] = deque(maxlen=history_windows)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag); Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []; iteration_history: List[Dict] = []
    for rid, event in enumerate(get_stream_events(cfg['num_cycles'], cfg['windows_per_domain'], cfg['target_events'])):
        train_loader, eval_loader, _train_rows, _eval_rows = make_window_loaders(runtime, cfg, event, rid, shuffle_train=True)
        before = evaluate_metrics(model, eval_loader, device)
        concept = encode_window_concept(model, train_loader, encoder, device, max_batches=max_batches)
        concepts.append(concept.detach().cpu())
        hist = stack_history_concepts(list(concepts), history_windows=history_windows)
        pred_strength = float(torch.norm(hist[-1] - hist[0]).item() / max((hist[-1] - hist[0]).numel() ** 0.5, 1.0)) if len(concepts) > 1 else 0.0
        iteration_history.append({'round': rid, 'target_domain': f'CrisisMMD-{event}', 'action': 'DDG-DA', 'adapt_iter': 0, 'robust_risk': pred_strength, 'iter_after_acc': before['acc'], 'iter_after_macro_f1': before['macro_f1'], 'rollback': 0})
        for p in model.parameters(): p.requires_grad = False
        for p in model.classifier.parameters(): p.requires_grad = True
        for blk in model.backbone.vilt.encoder.layer[-max(1, int(last_n_blocks)):]:
            for p in blk.parameters(): p.requires_grad = True
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        t0 = time.time(); monitor.start(); step = 0
        while step < ddg_steps:
            for batch_t in train_loader:
                bt = batch_to_device(batch_t, device)
                bt['pixel_values'] = random_drift_augment_batch(bt['pixel_values'], min(1.0, 4.0 * pred_strength))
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
                if step % max(cfg['iter_eval_every'], 1) == 0 or step == ddg_steps:
                    it = evaluate_metrics(model, eval_loader, device)
                    iteration_history.append({'round': rid, 'target_domain': f'CrisisMMD-{event}', 'action': 'DDG-DA', 'adapt_iter': step, 'robust_risk': pred_strength, 'loss_total': float(loss.detach().item()), 'loss_t': float(loss_t.detach().item()), 'loss_src': float(loss_src.detach().item()), 'loss_l2': float(loss_l2.detach().item()), 'iter_after_acc': it['acc'], 'iter_after_macro_f1': it['macro_f1'], 'rollback': 0})
                if step >= ddg_steps: break
        after = evaluate_metrics(model, eval_loader, device)
        monitor.stop(); elapsed = time.time() - t0
        row = base_round_row(rid, event, 'DDG-DA', before, after, elapsed, monitor.summarize(), action_steps=ddg_steps, robust_risk=pred_strength, risk_score=pred_strength, rollback=0)
        history.append(row)
        logger.info(f"[round={rid}] CrisisMMD-{event} action=DDG-DA strength={pred_strength:.4f} acc={before['acc']:.4f}->{after['acc']:.4f}")
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg, cfg['iter_eval_every']))
    summary = finalize_summary(history, iteration_history, cfg, cfg['iter_eval_every'])
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
