"""
Source-only ASR online baseline:
- Load source-finetuned Conformer-L.
- No target adaptation.
- Evaluate each streaming window and log WER metrics.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.speech_recognition.audio_data import (
    DOMAINS,
    SOURCE_CKPT_DEFAULT,
    STREAM_ROOT_DEFAULT,
    LibriSpeechStreamDataset,
    collate_audio,
    collect_noise_files,
    forward_ctc,
    get_vocabulary,
    greedy_decode,
    load_jsonl,
    sample_subset,
    word_error_rate,
)
from applications.speech_recognition.resource_monitor import NvidiaResourceMonitor


set_random_seed(1)
torch.set_num_threads(4)


def _stabilize_cuda():
    if os.environ.get('DA_DISABLE_CUDNN', '1') == '1':
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _disable_spec_augment(model):
    if os.environ.get('DA_DISABLE_SPEC_AUG', '1') == '1' and hasattr(model, 'spec_augmentation'):
        model.spec_augmentation = None


def _build_loader(stream_root: str, domain: str, n_samples: int, bs: int, workers: int, seed: int, noise_files: List[str]):
    rows = load_jsonl(os.path.join(stream_root, f'{domain}.jsonl'))
    ds = LibriSpeechStreamDataset(
        rows,
        domain=domain,
        max_seconds=float(os.environ.get('DA_MAX_AUDIO_SECONDS', '12')),
        noise_files=noise_files,
        seed=seed,
    )
    if n_samples > 0:
        ds = sample_subset(ds, n_samples, seed=seed)
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True, collate_fn=collate_audio)


def _evaluate_wer(model, loader: DataLoader, device: torch.device, vocab: List[str]) -> float:
    model.eval()
    refs: List[str] = []
    hyps: List[str] = []
    with torch.no_grad():
        for batch in loader:
            audio = batch['audio'].to(device, non_blocking=True)
            audio_len = batch['audio_len'].to(device, non_blocking=True)
            log_probs, encoded_lengths = forward_ctc(model, audio, audio_len)
            refs.extend(batch['text'])
            hyps.extend(greedy_decode(log_probs, vocab, encoded_lengths))
    return word_error_rate(refs, hyps)


def main():
    import nemo.collections.asr as nemo_asr

    _stabilize_cuda()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'source-only-asr')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '5'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '1'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '0'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '32'))
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    stream_root = os.environ.get('DA_ASR_STREAM_ROOT', STREAM_ROOT_DEFAULT)
    noise_root = os.environ.get('DA_NOISE_ROOT', '')
    noise_files = collect_noise_files(noise_root)

    model = nemo_asr.models.EncDecCTCModel.restore_from(source_ckpt, map_location='cpu')
    _disable_spec_augment(model)
    model.to(device)
    vocab = get_vocabulary(model)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)

    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    clear_guard_loader = _build_loader(stream_root, 'clean_speakers', int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', str(max(eval_samples, 64)))), bs, workers, 42, noise_files)

    stream_domains: List[str] = []
    for _ in range(num_cycles):
        for d in DOMAINS:
            for _w in range(windows_per_domain):
                stream_domains.append(d)

    for rid, domain in enumerate(stream_domains):
        domain_name = f'LibriSpeech-{domain}'
        eval_loader = _build_loader(stream_root, domain, eval_samples, bs, workers, 1000 + rid, noise_files)
        t0 = time.time()
        monitor.start()
        wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_wer = _evaluate_wer(model, clear_guard_loader, device, vocab)
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()

        iteration_history.append(
            {
                'round': int(rid),
                'target_domain': domain_name,
                'action': 'Source-Only',
                'adapt_iter': 0,
                'robust_risk': 0.0,
                'loss_total': 0.0,
                'loss_t': 0.0,
                'loss_src': 0.0,
                'loss_l2': 0.0,
                'iter_after_wer': float(wer),
                'iter_clear_after_wer': float(clear_wer),
                'rollback': 0,
            }
        )
        row = {
            'round': rid,
            'target_domain': domain_name,
            'action': 'Source-Only',
            'action_steps': 0,
            'severity': 0.0,
            'risk_mean': 0.0,
            'uncertainty': 0.0,
            'risk_score': 0.0,
            'novelty': 0.0,
            'robust_risk': 0.0,
            'before_wer': float(wer),
            'after_wer': float(wer),
            'delta_wer': 0.0,
            'clear_before_wer': float(clear_wer),
            'clear_after_wer': float(clear_wer),
            'rollback': 0,
            'retraining_time_s': float(elapsed),
            'noise_files': int(len(noise_files)),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {domain_name} action=Source-Only wer={wer:.4f}')

    with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys()))
        writer.writeheader()
        writer.writerows(iteration_history)

    summary = {
        'num_rounds': len(history),
        'num_cycles': num_cycles,
        'windows_per_domain': windows_per_domain,
        'avg_before_wer': float(sum(h['before_wer'] for h in history) / max(len(history), 1)),
        'avg_after_wer': float(sum(h['after_wer'] for h in history) / max(len(history), 1)),
        'avg_delta_wer': 0.0,
        'total_energy_j': float(sum(h['energy_j'] for h in history)),
        'avg_gpu_mem_mb': float(sum(h['avg_gpu_mem_mb'] for h in history) / max(len(history), 1)),
        'num_iteration_records': len(iteration_history),
        'iter_eval_every': 0,
        'noise_files': int(len(noise_files)),
        'noise_root': noise_root,
    }
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

