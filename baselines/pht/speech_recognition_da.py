"""
PHT-style ASR online baseline.

For CTC ASR, the proactive threshold movement is implemented as a small
movement of the decoder output bias according to the current unlabeled window's
pseudo-token distribution.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
from torch import nn

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.speech_recognition.audio_data import DOMAINS, SOURCE_CKPT_DEFAULT, STREAM_ROOT_DEFAULT, collect_noise_files, forward_ctc, get_vocabulary
from applications.speech_recognition.resource_monitor import NvidiaResourceMonitor
from baselines.risk_controller.speech_recognition_da import _build_loader, _disable_spec_augment, _evaluate_wer, _stabilize_cuda


set_random_seed(1)
torch.set_num_threads(4)


def _find_decoder_bias(model):
    candidates = []
    for module in model.decoder.modules():
        if isinstance(module, (nn.Linear, nn.Conv1d)) and module.bias is not None:
            candidates.append(module.bias)
    if not candidates:
        raise RuntimeError('PHT baseline cannot find a decoder bias tensor')
    return candidates[-1]


@torch.no_grad()
def _move_decoder_bias(model, train_loader, device, vocab_size: int, source_bias: torch.Tensor, step_size: float, max_shift: float, source_anchor: float):
    bias = _find_decoder_bias(model)
    counts = torch.zeros_like(bias.detach(), dtype=torch.float32, device=device)
    total_frames = 0
    model.eval()
    for batch in train_loader:
        audio = batch['audio'].to(device, non_blocking=True)
        audio_len = batch['audio_len'].to(device, non_blocking=True)
        log_probs, encoded_len = forward_ctc(model, audio, audio_len)
        pred = log_probs.argmax(dim=-1)
        for b in range(pred.shape[0]):
            n = int(encoded_len[b].item())
            vals = pred[b, :n]
            vals = vals[(vals >= 0) & (vals < counts.numel())]
            if vals.numel() > 0:
                counts.scatter_add_(0, vals, torch.ones_like(vals, dtype=torch.float32))
                total_frames += int(vals.numel())
    if total_frames <= 0:
        return {'pht_total_frames': 0, 'pht_mean_abs_bias_shift': 0.0}
    freq = (counts + 1.0) / float(total_frames + counts.numel())
    target = torch.log(freq)
    target = target - target.mean()
    delta = torch.clamp(step_size * target, min=-max_shift, max=max_shift)
    if bias.numel() != source_bias.numel():
        source = bias.detach()
    else:
        source = source_bias.to(device)
    new_bias = bias.detach() + delta
    if source_anchor > 0:
        new_bias = (1.0 - source_anchor) * new_bias + source_anchor * source
    bias.copy_(new_bias)
    return {
        'pht_total_frames': int(total_frames),
        'pht_mean_abs_bias_shift': float(delta.abs().mean().item()),
        'pht_max_abs_bias_shift': float(delta.abs().max().item()),
        'pht_vocab_size': int(vocab_size),
    }


def main():
    import nemo.collections.asr as nemo_asr

    _stabilize_cuda()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'pht-asr')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '5'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '1'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '0'))
    train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '32'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '32'))
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    stream_root = os.environ.get('DA_ASR_STREAM_ROOT', STREAM_ROOT_DEFAULT)
    noise_root = os.environ.get('DA_NOISE_ROOT', '')
    noise_files = collect_noise_files(noise_root)
    step_size = float(os.environ.get('DA_PHT_STEP_SIZE', '0.05'))
    max_shift = float(os.environ.get('DA_PHT_MAX_BIAS_SHIFT', '0.25'))
    source_anchor = float(os.environ.get('DA_PHT_SOURCE_ANCHOR', '0.1'))

    model = nemo_asr.models.EncDecCTCModel.restore_from(source_ckpt, map_location='cpu')
    _disable_spec_augment(model)
    model.to(device)
    vocab = get_vocabulary(model)
    source_bias = _find_decoder_bias(model).detach().clone().cpu()
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    clear_guard_loader = _build_loader(stream_root, 'clean_speakers', max(eval_samples, 64), bs, workers, 42, noise_files, shuffle=False)

    stream_domains = [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]
    for rid, domain in enumerate(stream_domains):
        domain_name = f'LibriSpeech-{domain}'
        seed = 1000 + rid
        train_loader = _build_loader(stream_root, domain, train_samples, bs, workers, seed, noise_files, shuffle=False)
        eval_loader = _build_loader(stream_root, domain, eval_samples, bs, workers, seed + 13, noise_files, shuffle=False)
        before_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_before = _evaluate_wer(model, clear_guard_loader, device, vocab)
        t0 = time.time()
        monitor.start()
        stats = _move_decoder_bias(model, train_loader, device, len(vocab), source_bias, step_size, max_shift, source_anchor)
        after_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_after = _evaluate_wer(model, clear_guard_loader, device, vocab)
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()
        iteration_history.append(
            {
                'round': int(rid),
                'target_domain': domain_name,
                'action': 'PHT',
                'adapt_iter': 1,
                'robust_risk': 0.0,
                'loss_total': 0.0,
                'loss_t': 0.0,
                'loss_src': 0.0,
                'loss_l2': 0.0,
                'iter_after_wer': float(after_wer),
                'iter_clear_after_wer': float(clear_after),
                'rollback': 0,
                **stats,
            }
        )
        row = {
            'round': rid,
            'target_domain': domain_name,
            'action': 'PHT',
            'action_steps': 1,
            'severity': 0.0,
            'risk_mean': 0.0,
            'uncertainty': 0.0,
            'risk_score': 0.0,
            'novelty': 0.0,
            'robust_risk': 0.0,
            'before_wer': float(before_wer),
            'after_wer': float(after_wer),
            'delta_wer': float(after_wer - before_wer),
            'clear_before_wer': float(clear_before),
            'clear_after_wer': float(clear_after),
            'rollback': 0,
            'retraining_time_s': float(elapsed),
            'noise_files': int(len(noise_files)),
            **stats,
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {domain_name} action=PHT wer={before_wer:.4f}->{after_wer:.4f}')

    _write_outputs(log_dir, history, iteration_history, num_cycles, windows_per_domain, noise_root)


def _write_outputs(log_dir: str, history: List[Dict], iteration_history: List[Dict], num_cycles: int, windows_per_domain: int, noise_root: str):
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
        'iter_eval_every': 1,
        'noise_files': int(history[0].get('noise_files', 0)) if history else 0,
        'noise_root': noise_root,
    }
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

