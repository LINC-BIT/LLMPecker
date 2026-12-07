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

from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.multimodal.da_baselines import (
    batch_to_device,
    build_loader,
    finalize_summary,
    forward_backbone,
    get_stream_domains,
    prepare_common_runtime,
    random_augment_pixel_values,
    save_standard_outputs,
)
from applications.multimodal.driver_attention import DATA_ROOT_DEFAULT, DOMAINS, MODEL_ROOT_DEFAULT, SOURCE_CKPT_DEFAULT, set_seed
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
set_seed(1)
torch.set_num_threads(4)


def _ema_update(teacher, student, alpha: float):
    with torch.no_grad():
        for p_t, p_s in zip(teacher.parameters(), student.parameters()):
            p_t.data.mul_(alpha).add_(p_s.data, alpha=1.0 - alpha)


def _stochastic_restore(student, source_anchor: Dict[str, torch.Tensor], restore_prob: float):
    if restore_prob <= 0.0:
        return
    with torch.no_grad():
        for name, p in student.named_parameters():
            if not p.requires_grad or name not in source_anchor:
                continue
            mask = torch.rand_like(p) < restore_prob
            if mask.any():
                p.data[mask] = source_anchor[name].to(p.device, dtype=p.dtype)[mask]


def _teacher_pseudo_probs(batch, device, source_ref, teacher, conf_th: float, n_aug: int):
    with torch.no_grad():
        batch_d = batch_to_device(batch, device)
        src_logits, _, _ = forward_backbone(source_ref, batch_d, device)
        src_probs = torch.softmax(src_logits, dim=1)
        src_conf = src_probs.max(dim=1).values
        teacher_logits, _, _ = forward_backbone(teacher, batch_d, device)
        teacher_base = torch.softmax(teacher_logits, dim=1)
        low_mask = src_conf < conf_th
        if low_mask.any() and n_aug > 0:
            aug_probs = []
            for _ in range(n_aug):
                aug_batch = dict(batch_d)
                aug_batch['pixel_values'] = random_augment_pixel_values(batch_d['pixel_values'], strength=0.25)
                aug_logits, _, _ = forward_backbone(teacher, aug_batch, device)
                aug_probs.append(torch.softmax(aug_logits, dim=1))
            teacher_aug = torch.stack(aug_probs, dim=0).mean(dim=0)
            teacher_base[low_mask] = teacher_aug[low_mask]
        return teacher_base


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'cotta-mm-da')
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
    num_steps = int(os.environ.get('DA_COTTA_STEPS', os.environ.get('DA_A2_STEPS', '16')))
    ema_alpha = float(os.environ.get('DA_COTTA_EMA_ALPHA', '0.999'))
    conf_th = float(os.environ.get('DA_COTTA_CONF_TH', '0.70'))
    n_aug = int(os.environ.get('DA_COTTA_N_AUG', '2'))
    restore_prob = float(os.environ.get('DA_COTTA_RESTORE_PROB', '0.001'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '4'))

    runtime = prepare_common_runtime(
        batch_size=batch_size,
        workers=workers,
        eval_samples=eval_samples,
        clear_guard_samples=clear_guard_samples,
        source_replay_samples=0,
        source_replay_batch=0,
        use_source_replay=False,
        data_root=data_root,
        model_root=model_root,
        source_ckpt=source_ckpt,
        device=device,
    )
    student = runtime['model']
    for p in student.parameters():
        p.requires_grad = True
    teacher = deepcopy(student).to(device)
    source_ref = deepcopy(student).to(device)
    source_anchor = {name: p.detach().cpu().clone() for name, p in student.named_parameters()}
    clear_guard_loader = runtime['clear_guard_loader']
    processor = runtime['processor']

    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    stream_domains = get_stream_domains(num_cycles, windows_per_domain, DOMAINS)

    for rid, domain in enumerate(stream_domains):
        domain_name = f'BDD-A-{domain}'
        train_loader, _ = build_loader(data_root, f'{domain}.jsonl', train_samples, batch_size, workers, 1000 + rid, processor, True)
        eval_loader, _ = build_loader(data_root, f'{domain}.jsonl', eval_samples, batch_size, workers, 2000 + rid, processor, False)
        before_acc = runtime['model'] and 0.0
        before_acc = 0.0
        from applications.multimodal.driver_attention import evaluate_accuracy
        before_acc = evaluate_accuracy(teacher, eval_loader, device)
        clear_before_acc = evaluate_accuracy(teacher, clear_guard_loader, device)
        pre_state = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}
        iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': 'CoTTA', 'adapt_iter': 0, 'robust_risk': 0.0, 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_acc': float(before_acc), 'iter_clear_after_acc': float(clear_before_acc), 'rollback': 0})

        params = [p for p in student.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr)
        t0 = time.time()
        monitor.start()
        step = 0
        while step < num_steps:
            for batch in train_loader:
                teacher_probs = _teacher_pseudo_probs(batch, device, source_ref, teacher, conf_th=conf_th, n_aug=n_aug)
                batch_d = batch_to_device(batch, device)
                logits, _, _ = forward_backbone(student, batch_d, device)
                logp = F.log_softmax(logits, dim=1)
                loss_t = -(teacher_probs * logp).sum(dim=1).mean()
                loss = loss_t
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                _ema_update(teacher, student, alpha=ema_alpha)
                _stochastic_restore(student, source_anchor, restore_prob=restore_prob)
                step += 1
                if step % max(iter_eval_every, 1) == 0 or step == num_steps:
                    iter_after_acc = evaluate_accuracy(teacher, eval_loader, device)
                    iter_clear_after_acc = evaluate_accuracy(teacher, clear_guard_loader, device)
                    iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': 'CoTTA', 'adapt_iter': int(step), 'robust_risk': 0.0, 'loss_total': float(loss.detach().item()), 'loss_t': float(loss_t.detach().item()), 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_acc': float(iter_after_acc), 'iter_clear_after_acc': float(iter_clear_after_acc), 'rollback': 0})
                if step >= num_steps:
                    break
        after_acc = evaluate_accuracy(teacher, eval_loader, device)
        clear_after_acc = evaluate_accuracy(teacher, clear_guard_loader, device)
        rollback = 0
        if clear_after_acc < clear_before_acc - clear_guard_max_drop:
            teacher.load_state_dict(pre_state, strict=False)
            student.load_state_dict(pre_state, strict=False)
            after_acc = evaluate_accuracy(teacher, eval_loader, device)
            clear_after_acc = evaluate_accuracy(teacher, clear_guard_loader, device)
            rollback = 1
        monitor.stop()
        elapsed = time.time() - t0
        row = {'round': rid, 'target_domain': domain_name, 'action': 'CoTTA', 'action_steps': num_steps, 'severity': 0.0, 'risk_mean': 0.0, 'uncertainty': 0.0, 'risk_score': 0.0, 'novelty': 0.0, 'robust_risk': 0.0, 'before_acc': float(before_acc), 'after_acc': float(after_acc), 'delta_acc': float(after_acc - before_acc), 'clear_before_acc': float(clear_before_acc), 'clear_after_acc': float(clear_after_acc), 'rollback': rollback, 'retraining_time_s': float(elapsed), **monitor.summarize()}
        history.append(row)
        logger.info(f'[round={rid}] {domain_name} action=CoTTA acc={before_acc:.4f}->{after_acc:.4f}')
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, num_cycles, windows_per_domain, iter_eval_every))

    summary = finalize_summary(history, iteration_history, num_cycles, windows_per_domain, iter_eval_every)
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
