"""
AdaShift-style ASR online baseline.

This version keeps a small bank of adaptive parameter states and triggers
entropy adaptation when the environment embedding distance exceeds a threshold.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List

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


def _adaptive_names(model, last_n_layers: int):
    names = set()
    for n, _p in model.decoder.named_parameters(prefix='decoder'):
        names.add(n)
    layers = getattr(getattr(model, 'encoder', None), 'layers', None)
    if layers is None:
        layers = getattr(getattr(getattr(model, 'encoder', None), 'encoder', None), 'layers', None)
    if layers is not None:
        total = len(list(layers))
        start = max(0, total - max(1, int(last_n_layers)))
        for idx in range(start, total):
            for n, _p in list(layers)[idx].named_parameters(prefix=f'encoder.layers.{idx}'):
                names.add(n)
    return names


def _extract_state(model, names):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in names}


def _load_state(model, state):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in state:
                p.copy_(state[n].to(p.device))


@torch.no_grad()
def _env_embedding(model, loader, device, max_batches: int):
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
        rows.append(torch.stack([ent.mean(), ent.std(unbiased=False), enc.float().mean() / 100.0]))
    if not rows:
        return torch.zeros(3)
    return torch.stack(rows).mean(dim=0).detach().cpu()


def main():
    import nemo.collections.asr as nemo_asr

    _stabilize_cuda()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'adashift-asr')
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
    trigger_window = int(os.environ.get('DA_ADASHIFT_TRIGGER_WINDOW', '2'))
    trigger_th = float(os.environ.get('DA_ADASHIFT_TRIGGER_TH', '0.02'))
    max_states = int(os.environ.get('DA_ADASHIFT_MAX_STATES', '4'))
    steps = int(os.environ.get('DA_ADASHIFT_STEPS', os.environ.get('DA_A2_STEPS', '8')))
    lr = float(os.environ.get('DA_ADASHIFT_ADAPTER_LR', os.environ.get('DA_LR', '1e-5')))
    last_n_layers = int(os.environ.get('DA_ADASHIFT_LAST_N_LAYERS', '2'))
    pseudo_thresh = float(os.environ.get('DA_PSEUDO_THRESH', '0.65'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '4'))

    model = nemo_asr.models.EncDecCTCModel.restore_from(source_ckpt, map_location='cpu')
    _disable_spec_augment(model)
    model.to(device)
    vocab = get_vocabulary(model)
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    adaptive_names = _adaptive_names(model, last_n_layers)
    state_bank: List[Dict[str, torch.Tensor]] = [_extract_state(model, adaptive_names)]
    emb_history: List[torch.Tensor] = []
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
        train_loader = _build_loader(stream_root, domain, train_samples, bs, workers, seed, noise_files, shuffle=True)
        eval_loader = _build_loader(stream_root, domain, eval_samples, bs, workers, seed + 13, noise_files, shuffle=False)
        cur_emb = _env_embedding(model, train_loader, device, max_batches=max(1, trigger_window))
        if emb_history:
            dist = float(torch.norm(cur_emb - torch.stack(emb_history[-trigger_window:]).mean(dim=0)).item())
        else:
            dist = 0.0
        triggered = int(dist >= trigger_th)
        before_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_before = _evaluate_wer(model, clear_guard_loader, device, vocab)
        t0 = time.time()
        monitor.start()
        if triggered:
            _load_state(model, state_bank[-1])
            _unsupervised_adapt(model, train_loader, device, vocab, 'A2', steps, lr, None, 0.0, anchor_params, 0.0, pseudo_thresh, iter_eval_every, eval_loader, clear_guard_loader, rid, domain_name, dist, iteration_history)
            state_bank.append(_extract_state(model, adaptive_names))
            state_bank = state_bank[-max_states:]
        else:
            iteration_history.append({'round': int(rid), 'target_domain': domain_name, 'action': 'AdaShift-skip', 'adapt_iter': 0, 'robust_risk': float(dist), 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_wer': float(before_wer), 'iter_clear_after_wer': float(clear_before), 'rollback': 0})
        after_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_after = _evaluate_wer(model, clear_guard_loader, device, vocab)
        monitor.stop()
        emb_history.append(cur_emb)
        res_m = monitor.summarize()
        row = {'round': rid, 'target_domain': domain_name, 'action': 'AdaShift', 'action_steps': steps if triggered else 0, 'severity': float(dist), 'risk_mean': float(dist), 'uncertainty': 0.0, 'risk_score': float(dist), 'novelty': 0.0, 'robust_risk': float(dist), 'triggered': triggered, 'before_wer': float(before_wer), 'after_wer': float(after_wer), 'delta_wer': float(after_wer - before_wer), 'clear_before_wer': float(clear_before), 'clear_after_wer': float(clear_after), 'rollback': 0, 'retraining_time_s': float(time.time() - t0), 'noise_files': int(len(noise_files)), **res_m}
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {domain_name} action=AdaShift trigger={triggered} dist={dist:.4f} wer={before_wer:.4f}->{after_wer:.4f}')

    _write_outputs(log_dir, history, iteration_history, num_cycles, windows_per_domain, iter_eval_every, noise_root, {'adashift_trigger_window': trigger_window, 'adashift_trigger_th': trigger_th, 'adashift_steps': steps})


def _write_outputs(log_dir: str, history: List[Dict], iteration_history: List[Dict], num_cycles: int, windows_per_domain: int, iter_eval_every: int, noise_root: str, extra: Dict):
    with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for row in iteration_history for k in row.keys()}))
        writer.writeheader()
        writer.writerows(iteration_history)
    summary = {'num_rounds': len(history), 'num_cycles': num_cycles, 'windows_per_domain': windows_per_domain, 'avg_before_wer': float(sum(h['before_wer'] for h in history) / max(len(history), 1)), 'avg_after_wer': float(sum(h['after_wer'] for h in history) / max(len(history), 1)), 'avg_delta_wer': float(sum(h['delta_wer'] for h in history) / max(len(history), 1)), 'total_energy_j': float(sum(h['energy_j'] for h in history)), 'avg_gpu_mem_mb': float(sum(h['avg_gpu_mem_mb'] for h in history) / max(len(history), 1)), 'num_iteration_records': len(iteration_history), 'iter_eval_every': int(iter_eval_every), 'noise_files': int(history[0].get('noise_files', 0)) if history else 0, 'noise_root': noise_root, **extra}
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

