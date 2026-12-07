"""
MCD-DD ASR online baseline.

Each ASR window is represented by CTC posterior statistics. Drift is detected
from recent representation distances, then pseudo-label adaptation is triggered.
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List

import torch

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.speech_recognition.audio_data import DOMAINS, SOURCE_CKPT_DEFAULT, STREAM_ROOT_DEFAULT, collect_noise_files, forward_ctc, get_vocabulary
from applications.speech_recognition.resource_monitor import NvidiaResourceMonitor
from baselines.risk_controller.speech_recognition_da import _build_loader, _disable_spec_augment, _evaluate_wer, _stabilize_cuda, _unsupervised_adapt


set_random_seed(1)
torch.set_num_threads(4)


@torch.no_grad()
def _window_repr(model, loader, device, max_batches: int):
    model.eval()
    rows = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        audio = batch['audio'].to(device, non_blocking=True)
        audio_len = batch['audio_len'].to(device, non_blocking=True)
        lp, enc = forward_ctc(model, audio, audio_len)
        probs = lp.exp()
        ent = -(probs * lp).sum(dim=-1)
        rows.append(torch.stack([probs.mean(), probs.std(unbiased=False), ent.mean(), ent.std(unbiased=False), enc.float().mean() / 100.0]))
    if not rows:
        return torch.zeros(5)
    return torch.stack(rows).mean(dim=0).detach().cpu()


def main():
    import nemo.collections.asr as nemo_asr

    _stabilize_cuda()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'mcddd-asr')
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
    steps = int(os.environ.get('DA_MCDDD_STEPS', os.environ.get('DA_A2_STEPS', '8')))
    hist_n = int(os.environ.get('DA_MCDDD_HISTORY_WINDOWS', '4'))
    detect_batches = int(os.environ.get('DA_MCDDD_DETECT_BATCHES', '2'))
    threshold = float(os.environ.get('DA_MCDDD_THRESHOLD', '0.02'))
    pseudo_thresh = float(os.environ.get('DA_PSEUDO_THRESH', '0.65'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '4'))
    lambda_l2 = float(os.environ.get('DA_LAMBDA_L2', '1e-4'))

    model = nemo_asr.models.EncDecCTCModel.restore_from(source_ckpt, map_location='cpu')
    _disable_spec_augment(model)
    model.to(device)
    vocab = get_vocabulary(model)
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    clear_guard_loader = _build_loader(stream_root, 'clean_speakers', max(eval_samples, 64), bs, workers, 42, noise_files, shuffle=False)
    repr_history: Deque[torch.Tensor] = deque(maxlen=hist_n)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    stream_domains = [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]
    for rid, domain in enumerate(stream_domains):
        domain_name = f'LibriSpeech-{domain}'
        seed = 1000 + rid
        train_loader = _build_loader(stream_root, domain, train_samples, bs, workers, seed, noise_files, shuffle=True)
        detect_loader = _build_loader(stream_root, domain, train_samples, bs, workers, seed, noise_files, shuffle=False)
        eval_loader = _build_loader(stream_root, domain, eval_samples, bs, workers, seed + 13, noise_files, shuffle=False)
        cur_repr = _window_repr(model, detect_loader, device, detect_batches)
        if repr_history:
            center = torch.stack(list(repr_history)).mean(dim=0)
            mcd_score = float(torch.norm(cur_repr - center).item())
        else:
            mcd_score = 0.0
        drift_detected = int(mcd_score >= threshold)
        before_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_before = _evaluate_wer(model, clear_guard_loader, device, vocab)
        t0 = time.time()
        monitor.start()
        if drift_detected:
            _unsupervised_adapt(model, train_loader, device, vocab, 'A2', steps, lr, None, 0.0, anchor_params, lambda_l2, pseudo_thresh, iter_eval_every, eval_loader, clear_guard_loader, rid, domain_name, mcd_score, iteration_history)
        else:
            iteration_history.append({'round': int(rid), 'target_domain': domain_name, 'action': 'MCD-DD-skip', 'adapt_iter': 0, 'robust_risk': float(mcd_score), 'mcd_score': float(mcd_score), 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_wer': float(before_wer), 'iter_clear_after_wer': float(clear_before), 'rollback': 0})
        after_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_after = _evaluate_wer(model, clear_guard_loader, device, vocab)
        monitor.stop()
        repr_history.append(cur_repr)
        res_m = monitor.summarize()
        row = {'round': rid, 'target_domain': domain_name, 'action': 'MCD-DD', 'action_steps': steps if drift_detected else 0, 'severity': float(mcd_score), 'risk_mean': float(mcd_score), 'uncertainty': 0.0, 'risk_score': float(mcd_score), 'novelty': 0.0, 'robust_risk': float(mcd_score), 'mcd_score': float(mcd_score), 'drift_detected': drift_detected, 'before_wer': float(before_wer), 'after_wer': float(after_wer), 'delta_wer': float(after_wer - before_wer), 'clear_before_wer': float(clear_before), 'clear_after_wer': float(clear_after), 'rollback': 0, 'retraining_time_s': float(time.time() - t0), 'noise_files': int(len(noise_files)), **res_m}
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {domain_name} action=MCD-DD drift={drift_detected} score={mcd_score:.4f} wer={before_wer:.4f}->{after_wer:.4f}')

    with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for row in iteration_history for k in row.keys()}))
        writer.writeheader()
        writer.writerows(iteration_history)
    summary = {'num_rounds': len(history), 'num_cycles': num_cycles, 'windows_per_domain': windows_per_domain, 'avg_before_wer': float(sum(h['before_wer'] for h in history) / max(len(history), 1)), 'avg_after_wer': float(sum(h['after_wer'] for h in history) / max(len(history), 1)), 'avg_delta_wer': float(sum(h['delta_wer'] for h in history) / max(len(history), 1)), 'total_energy_j': float(sum(h['energy_j'] for h in history)), 'avg_gpu_mem_mb': float(sum(h['avg_gpu_mem_mb'] for h in history) / max(len(history), 1)), 'num_iteration_records': len(iteration_history), 'iter_eval_every': int(iter_eval_every), 'mcddd_steps': int(steps), 'mcddd_threshold': float(threshold), 'noise_files': int(len(noise_files)), 'noise_root': noise_root}
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

