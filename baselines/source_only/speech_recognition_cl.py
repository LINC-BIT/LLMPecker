from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch

from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.speech_recognition.continual_speech import (
    base_round_row,
    build_loader,
    build_stream_domains,
    build_source_guard_loader,
    evaluate_wer_and_uncertainty,
    finalize_summary,
    get_common_cfg,
    load_source_model,
    save_standard_outputs,
    stabilize_cuda,
    collect_noise_files,
)
from applications.speech_recognition.resource_monitor import NvidiaResourceMonitor
from applications.speech_recognition.audio_data import get_vocabulary


set_random_seed(1)
torch.set_num_threads(4)


def main():
    stabilize_cuda()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_common_cfg()
    out_tag = os.environ.get('CL_TAG', 'source-only-asr-cl')
    cfg['out_tag'] = out_tag
    gpu_idx = cfg['gpu_idx']
    noise_files = collect_noise_files(cfg['noise_root'])

    model = load_source_model(cfg['source_ckpt'], device)
    vocab = get_vocabulary(model)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    history: List[Dict] = []
    iteration_history: List[Dict] = []
    clear_guard_loader = build_source_guard_loader(cfg['stream_root'], int(os.environ.get('CL_CLEAR_GUARD_SAMPLES', str(max(cfg['eval_samples'], 64)))), cfg['batch_size'], cfg['workers'], 42, noise_files)
    stream_domains = build_stream_domains(cfg['num_cycles'], cfg['windows_per_domain'], cfg['task_order'])

    for rid, domain in enumerate(stream_domains):
        domain_name = f'LibriSpeech-{domain}'
        eval_loader = build_loader(cfg['stream_root'], domain, cfg['eval_samples'], cfg['batch_size'], cfg['workers'], 1000 + rid, noise_files, shuffle=False, max_seconds=cfg['max_audio_seconds'])

        t0 = time.time()
        monitor.start()
        before = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
        clear_before = evaluate_wer_and_uncertainty(model, clear_guard_loader, device, vocab)
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()

        iteration_history.append({
            'round': int(rid),
            'target_domain': domain_name,
            'action': 'Source-Only',
            'adapt_iter': 0,
            'robust_risk': 0.0,
            'loss_total': 0.0,
            'loss_t': 0.0,
            'loss_src': 0.0,
            'loss_l2': 0.0,
            'iter_after_wer': float(before['wer']),
            'iter_after_word_accuracy': float(before['word_accuracy']),
            'iter_clear_after_wer': float(clear_before['wer']),
            'iter_clear_after_word_accuracy': float(clear_before['word_accuracy']),
            'rollback': 0,
        })

        row = base_round_row(
            rid,
            domain_name,
            'Source-Only',
            before['wer'],
            before['wer'],
            elapsed,
            res_m,
            action_steps=0,
            clear_before_wer=clear_before['wer'],
            clear_after_wer=clear_before['wer'],
            noise_files=int(len(noise_files)),
            rollback=0,
        )
        history.append(row)
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg))
        logger.info(f'[round={rid}] {domain_name} action=Source-Only wer={before["wer"]:.4f}')

    summary = finalize_summary(history, iteration_history, cfg, extra={'noise_files': int(len(noise_files))})
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
