"""
PROCEED-style ASR online baseline.

This ASR adaptation keeps the same online protocol spirit as the image
classification baseline: adapt from the previous observed window, then evaluate
the current window. The proactive drift signal is logged as delta_norm.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.speech_recognition.audio_data import (
    DOMAINS,
    SOURCE_CKPT_DEFAULT,
    STREAM_ROOT_DEFAULT,
    collect_noise_files,
    get_vocabulary,
)
from applications.speech_recognition.controller import DriftRiskController
from applications.speech_recognition.resource_monitor import NvidiaResourceMonitor
from baselines.risk_controller.speech_recognition_da import (
    _build_loader,
    _build_source_replay_loader,
    _disable_spec_augment,
    _evaluate_wer,
    _infinite_iterator,
    _stabilize_cuda,
    _unsupervised_adapt,
)


set_random_seed(1)
torch.set_num_threads(4)


def _proceed_steps() -> int:
    return int(os.environ.get('DA_PROCEED_STEPS', os.environ.get('DA_A2_STEPS', '8')))


def main():
    import nemo.collections.asr as nemo_asr

    _stabilize_cuda()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'proceed-asr')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '5'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '1'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '0'))
    train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '32'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '32'))
    lr = float(os.environ.get('DA_LR', '1e-5'))
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    stream_root = os.environ.get('DA_ASR_STREAM_ROOT', STREAM_ROOT_DEFAULT)
    noise_root = os.environ.get('DA_NOISE_ROOT', '')
    noise_files = collect_noise_files(noise_root)
    pseudo_thresh = float(os.environ.get('DA_PSEUDO_THRESH', '0.65'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '4'))
    source_replay_samples = int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '64'))
    source_replay_bs = int(os.environ.get('DA_SOURCE_REPLAY_BATCH', '1'))
    lambda_src = float(os.environ.get('DA_LAMBDA_SRC', '0.7'))
    lambda_l2 = float(os.environ.get('DA_LAMBDA_L2', '1e-4'))

    model = nemo_asr.models.EncDecCTCModel.restore_from(source_ckpt, map_location='cpu')
    _disable_spec_augment(model)
    model.to(device)
    vocab = get_vocabulary(model)
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    controller = DriftRiskController()
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)

    source_replay_iter = None
    if os.environ.get('DA_USE_SOURCE_REPLAY', '1') == '1':
        src_loader = _build_source_replay_loader(stream_root, source_replay_samples, source_replay_bs, workers, 2027)
        source_replay_iter = _infinite_iterator(src_loader)

    clear_guard_loader = _build_loader(stream_root, 'clean_speakers', max(eval_samples, 64), bs, workers, 42, noise_files, shuffle=False)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    prev_train_loader = None
    prev_domain_name: Optional[str] = None
    prev_severity = 0.0

    stream_domains: List[str] = []
    for _ in range(num_cycles):
        for d in DOMAINS:
            for _w in range(windows_per_domain):
                stream_domains.append(d)

    for rid, domain in enumerate(stream_domains):
        domain_name = f'LibriSpeech-{domain}'
        seed = 1000 + rid
        train_loader = _build_loader(stream_root, domain, train_samples, bs, workers, seed, noise_files, shuffle=True)
        eval_loader = _build_loader(stream_root, domain, eval_samples, bs, workers, seed + 13, noise_files, shuffle=False)

        severity = controller.estimate_severity(domain_name)
        delta_norm = abs(severity - prev_severity)
        before_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_before = _evaluate_wer(model, clear_guard_loader, device, vocab)
        t0 = time.time()
        monitor.start()
        if prev_train_loader is not None:
            _unsupervised_adapt(
                model=model,
                train_loader=prev_train_loader,
                device=device,
                vocab=vocab,
                action_name='A2',
                num_steps=_proceed_steps(),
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
                robust_risk=delta_norm,
                iteration_history=iteration_history,
            )
        after_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_after = _evaluate_wer(model, clear_guard_loader, device, vocab)
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()

        if prev_train_loader is None:
            iteration_history.append(
                {
                    'round': int(rid),
                    'target_domain': domain_name,
                    'feedback_domain': '',
                    'action': 'PROCEED-warmup',
                    'adapt_iter': 0,
                    'loss_total': 0.0,
                    'loss_t': 0.0,
                    'loss_src': 0.0,
                    'loss_l2': 0.0,
                    'iter_after_wer': float(after_wer),
                    'iter_clear_after_wer': float(clear_after),
                    'delta_norm': float(delta_norm),
                    'rollback': 0,
                }
            )

        row = {
            'round': rid,
            'target_domain': domain_name,
            'feedback_domain': prev_domain_name or '',
            'action': 'PROCEED',
            'action_steps': 0 if prev_train_loader is None else _proceed_steps(),
            'severity': float(severity),
            'risk_mean': 0.0,
            'uncertainty': 0.0,
            'risk_score': 0.0,
            'novelty': 0.0,
            'robust_risk': float(delta_norm),
            'delta_norm': float(delta_norm),
            'before_wer': float(before_wer),
            'after_wer': float(after_wer),
            'delta_wer': float(after_wer - before_wer),
            'clear_before_wer': float(clear_before),
            'clear_after_wer': float(clear_after),
            'rollback': 0,
            'retraining_time_s': float(elapsed),
            'noise_files': int(len(noise_files)),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {domain_name} action=PROCEED steps={row["action_steps"]} wer={before_wer:.4f}->{after_wer:.4f}')
        prev_train_loader = train_loader
        prev_domain_name = domain_name
        prev_severity = severity

    _write_outputs(log_dir, history, iteration_history, num_cycles, windows_per_domain, iter_eval_every, noise_root)


def _write_outputs(log_dir: str, history: List[Dict], iteration_history: List[Dict], num_cycles: int, windows_per_domain: int, iter_eval_every: int, noise_root: str):
    with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for row in iteration_history for k in row.keys()}))
        writer.writeheader()
        writer.writerows(iteration_history)
    summary = {
        'num_rounds': len(history),
        'num_cycles': num_cycles,
        'windows_per_domain': windows_per_domain,
        'avg_before_wer': float(sum(h['before_wer'] for h in history) / max(len(history), 1)),
        'avg_after_wer': float(sum(h['after_wer'] for h in history) / max(len(history), 1)),
        'avg_delta_wer': float(sum(h['delta_wer'] for h in history) / max(len(history), 1)),
        'total_energy_j': float(sum(h['energy_j'] for h in history)),
        'avg_gpu_mem_mb': float(sum(h['avg_gpu_mem_mb'] for h in history) / max(len(history), 1)),
        'num_iteration_records': len(iteration_history),
        'iter_eval_every': int(iter_eval_every),
        'noise_files': int(history[0].get('noise_files', 0)) if history else 0,
        'noise_root': noise_root,
    }
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

