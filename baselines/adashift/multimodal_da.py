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
    collect_named_param_state,
    extract_adaptive_state,
    finalize_summary,
    forward_backbone,
    get_stream_domains,
    load_adaptive_state,
    prepare_common_runtime,
    save_standard_outputs,
)
from applications.multimodal.driver_attention import DATA_ROOT_DEFAULT, DOMAINS, MODEL_ROOT_DEFAULT, SOURCE_CKPT_DEFAULT, evaluate_accuracy, inject_lora, set_seed
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
set_seed(1)
torch.set_num_threads(4)


@torch.no_grad()
def _extract_environment_embedding(model, loader, device: torch.device, max_batches: int):
    vals = []
    model.eval()
    for bid, batch in enumerate(loader):
        batch_d = batch_to_device(batch, device)
        out = model.backbone.vilt(
            input_ids=batch_d['input_ids'], attention_mask=batch_d['attention_mask'], pixel_values=batch_d['pixel_values'], pixel_mask=batch_d['pixel_mask'], return_dict=True, output_hidden_states=True
        )
        shallow = out.hidden_states[1]
        mean = shallow.mean(dim=1)
        var = shallow.var(dim=1, unbiased=False)
        vals.append(torch.cat([mean, var], dim=1).detach().cpu())
        if bid + 1 >= max_batches:
            break
    if not vals:
        return torch.zeros((1, model.classifier.in_features * 2))
    return torch.cat(vals, dim=0).mean(dim=0, keepdim=True)


def _wasserstein_1d(a: torch.Tensor, b: torch.Tensor) -> float:
    a_sorted = torch.sort(a.reshape(-1).float().cpu()).values
    b_sorted = torch.sort(b.reshape(-1).float().cpu()).values
    n = min(a_sorted.numel(), b_sorted.numel())
    return 0.0 if n == 0 else float(torch.mean(torch.abs(a_sorted[:n] - b_sorted[:n])).item())


def _batch_confidence(model, loader, device: torch.device, max_batches: int) -> float:
    vals = []
    model.eval()
    with torch.no_grad():
        for bid, batch in enumerate(loader):
            logits, _, _ = forward_backbone(model, batch, device)
            probs = torch.softmax(logits, dim=1)
            ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1)
            vals.append(float((-ent.mean()).item()))
            if bid + 1 >= max_batches:
                break
    return float(sum(vals) / max(len(vals), 1))


def _set_trainable_lora(model, train_classifier: bool):
    for p in model.parameters():
        p.requires_grad = False
    for name, p in model.named_parameters():
        if '.lora_A' in name or '.lora_B' in name:
            p.requires_grad = True
        if train_classifier and name.startswith('classifier.'):
            p.requires_grad = True


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'adashift-mm-da')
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
    lr = float(os.environ.get('DA_LR', '1e-4'))
    trigger_window = int(os.environ.get('DA_ADASHIFT_TRIGGER_WINDOW', '2'))
    trigger_th = float(os.environ.get('DA_ADASHIFT_TRIGGER_TH', '0.02'))
    adapter_bottleneck = int(os.environ.get('DA_ADASHIFT_ADAPTER_BOTTLENECK', '16'))
    history_states = int(os.environ.get('DA_ADASHIFT_MAX_STATES', '4'))
    num_steps = int(os.environ.get('DA_ADASHIFT_STEPS', os.environ.get('DA_A2_STEPS', '16')))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '4'))
    pseudo_thresh = float(os.environ.get('DA_PSEUDO_THRESH', '0.70'))
    score_batches = int(os.environ.get('DA_ADASHIFT_SCORE_BATCHES', '2'))
    train_classifier = os.environ.get('DA_LORA_TRAIN_CLASSIFIER', '1') == '1'

    runtime = prepare_common_runtime(batch_size, workers, eval_samples, clear_guard_samples, 0, 0, False, data_root, model_root, source_ckpt, device)
    model = runtime['model']
    inject_lora(model, last_n_blocks=max(1, len(model.backbone.vilt.encoder.layer) - 1), rank=adapter_bottleneck, alpha=2.0 * adapter_bottleneck, dropout=0.0, target_modules=['query', 'value'])
    model.to(device)
    _set_trainable_lora(model, train_classifier)
    clear_guard_loader = runtime['clear_guard_loader']
    processor = runtime['processor']
    env_history: Deque[torch.Tensor] = deque(maxlen=max(8, trigger_window + 1))
    state_bank: Deque[Dict] = deque(maxlen=history_states)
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
        pre_state = collect_named_param_state(model)
        env_emb = _extract_environment_embedding(model, train_loader, device, score_batches)
        env_history.append(env_emb)
        discrepancy = 0.0
        if len(env_history) >= max(2, trigger_window):
            discrepancy = _wasserstein_1d(env_history[-1], env_history[-trigger_window])
        trigger = discrepancy > trigger_th and len(env_history) >= trigger_window
        if trigger and len(state_bank) > 0:
            best = max(state_bank, key=lambda x: x['confidence'])
            load_adaptive_state(model, best['state'])
        iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': 'AdaShift', 'adapt_iter': 0, 'robust_risk': float(discrepancy), 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_acc': float(before_acc), 'iter_clear_after_acc': float(clear_before_acc), 'rollback': 0})
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr) if trigger and params else None
        t0 = time.time(); monitor.start(); step = 0
        while opt is not None and step < num_steps:
            for batch in train_loader:
                batch_d = batch_to_device(batch, device)
                logits, _, _ = forward_backbone(model, batch_d, device)
                probs = torch.softmax(logits, dim=1)
                conf, pseudo = probs.max(dim=1)
                mask = conf > pseudo_thresh
                loss_t = F.cross_entropy(logits[mask], pseudo[mask]) if mask.any() else logits.sum() * 0.0
                loss = loss_t
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
                if step % max(iter_eval_every, 1) == 0 or step == num_steps:
                    iter_after_acc = evaluate_accuracy(model, eval_loader, device)
                    iter_clear_after_acc = evaluate_accuracy(model, clear_guard_loader, device)
                    iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': 'AdaShift', 'adapt_iter': int(step), 'robust_risk': float(discrepancy), 'loss_total': float(loss.detach().item()), 'loss_t': float(loss_t.detach().item()), 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_acc': float(iter_after_acc), 'iter_clear_after_acc': float(iter_clear_after_acc), 'rollback': 0})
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
        confidence = _batch_confidence(model, eval_loader, device, score_batches)
        state_bank.append({'state': extract_adaptive_state(model), 'confidence': confidence, 'domain': domain_name})
        monitor.stop(); elapsed = time.time() - t0
        row = {'round': rid, 'target_domain': domain_name, 'action': 'AdaShift', 'action_steps': num_steps if trigger else 0, 'severity': 0.0, 'risk_mean': 0.0, 'uncertainty': 0.0, 'risk_score': float(discrepancy), 'novelty': 0.0, 'robust_risk': float(discrepancy), 'trigger': int(trigger), 'before_acc': float(before_acc), 'after_acc': float(after_acc), 'delta_acc': float(after_acc - before_acc), 'clear_before_acc': float(clear_before_acc), 'clear_after_acc': float(clear_after_acc), 'rollback': rollback, 'retraining_time_s': float(elapsed), **monitor.summarize()}
        history.append(row)
        logger.info(f'[round={rid}] {domain_name} action=AdaShift trigger={int(trigger)} acc={before_acc:.4f}->{after_acc:.4f}')
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, num_cycles, windows_per_domain, iter_eval_every))
    summary = finalize_summary(history, iteration_history, num_cycles, windows_per_domain, iter_eval_every)
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
