"""
MMD-UDA ASR online baseline.

Objective:
    L = CTC(source_labeled) + lambda_mmd * MMD2(source_repr, target_repr)
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.speech_recognition.audio_data import (
    DOMAINS,
    SOURCE_CKPT_DEFAULT,
    STREAM_ROOT_DEFAULT,
    collect_noise_files,
    ctc_loss,
    encode_texts,
    forward_ctc,
    get_vocabulary,
)
from applications.speech_recognition.resource_monitor import NvidiaResourceMonitor
from baselines.risk_controller.speech_recognition_da import (
    _build_loader,
    _build_source_replay_loader,
    _disable_spec_augment,
    _evaluate_wer,
    _infinite_iterator,
    _stabilize_cuda,
)


set_random_seed(1)
torch.set_num_threads(4)


def _rbf_kernel(x: torch.Tensor, y: torch.Tensor, gamma: float) -> torch.Tensor:
    x2 = (x * x).sum(dim=1, keepdim=True)
    y2 = (y * y).sum(dim=1, keepdim=True).T
    dist2 = (x2 + y2 - 2.0 * x @ y.T).clamp_min(0.0)
    return torch.exp(-gamma * dist2)


def _mmd2_rbf(x: torch.Tensor, y: torch.Tensor, gamma: float) -> torch.Tensor:
    return _rbf_kernel(x, x, gamma).mean() + _rbf_kernel(y, y, gamma).mean() - 2.0 * _rbf_kernel(x, y, gamma).mean()


def _repr_from_log_probs(log_probs: torch.Tensor, encoded_len: torch.Tensor) -> torch.Tensor:
    rows = []
    probs = log_probs.exp()
    for i in range(probs.shape[0]):
        n = max(1, int(encoded_len[i].item()))
        rows.append(probs[i, :n].mean(dim=0))
    return F.normalize(torch.stack(rows, dim=0), dim=1)


def _set_trainable(model, last_n_layers: int):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.decoder.parameters():
        p.requires_grad = True
    layers = getattr(getattr(model, 'encoder', None), 'layers', None)
    if layers is None:
        layers = getattr(getattr(getattr(model, 'encoder', None), 'encoder', None), 'layers', None)
    if layers is not None:
        for layer in list(layers)[-max(1, int(last_n_layers)):]:
            for p in layer.parameters():
                p.requires_grad = True


def _mmd_uda_adapt(
    model,
    train_loader,
    source_replay_iter,
    eval_loader,
    clear_guard_loader,
    device,
    vocab,
    num_steps: int,
    lr: float,
    lambda_mmd: float,
    gamma: float,
    last_n_layers: int,
    iter_eval_every: int,
    round_id: int,
    domain_name: str,
    iteration_history: List[Dict],
):
    _set_trainable(model, last_n_layers)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    step = 0
    while step < num_steps:
        for tgt in train_loader:
            src = next(source_replay_iter)
            xt = tgt['audio'].to(device, non_blocking=True)
            xt_len = tgt['audio_len'].to(device, non_blocking=True)
            xs = src['audio'].to(device, non_blocking=True)
            xs_len = src['audio_len'].to(device, non_blocking=True)
            targets, target_len = encode_texts(src['text'], vocab, device, model=model)
            lp_s, enc_s = forward_ctc(model, xs, xs_len)
            lp_t, enc_t = forward_ctc(model, xt, xt_len)
            loss_src = ctc_loss(model, lp_s, enc_s, targets, target_len)
            loss_mmd = _mmd2_rbf(_repr_from_log_probs(lp_s, enc_s), _repr_from_log_probs(lp_t, enc_t), gamma=gamma)
            loss = loss_src + lambda_mmd * loss_mmd
            if loss.requires_grad:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            step += 1
            if step % max(iter_eval_every, 1) == 0 or step == num_steps:
                iteration_history.append(
                    {
                        'round': int(round_id),
                        'target_domain': domain_name,
                        'action': 'MMD-UDA',
                        'adapt_iter': int(step),
                        'robust_risk': 0.0,
                        'loss_total': float(loss.detach().item()),
                        'loss_t': float(loss_mmd.detach().item()),
                        'loss_src': float(loss_src.detach().item()),
                        'loss_l2': 0.0,
                        'iter_after_wer': float(_evaluate_wer(model, eval_loader, device, vocab)),
                        'iter_clear_after_wer': float(_evaluate_wer(model, clear_guard_loader, device, vocab)),
                        'rollback': 0,
                    }
                )
            if step >= num_steps:
                break


def main():
    import nemo.collections.asr as nemo_asr

    _stabilize_cuda()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'mmd-uda-asr')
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
    steps = int(os.environ.get('DA_MMD_STEPS', os.environ.get('DA_A2_STEPS', '8')))
    lambda_mmd = float(os.environ.get('DA_MMD_LAMBDA', '0.5'))
    gamma = float(os.environ.get('DA_MMD_GAMMA', '1.0'))
    last_n_layers = int(os.environ.get('DA_MMD_LAST_N_LAYERS', '2'))
    source_replay_samples = int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '64'))
    source_replay_bs = int(os.environ.get('DA_SOURCE_REPLAY_BATCH', '1'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '4'))

    model = nemo_asr.models.EncDecCTCModel.restore_from(source_ckpt, map_location='cpu')
    _disable_spec_augment(model)
    model.to(device)
    vocab = get_vocabulary(model)
    src_loader = _build_source_replay_loader(stream_root, source_replay_samples, source_replay_bs, workers, 2031)
    source_replay_iter = _infinite_iterator(src_loader)
    clear_guard_loader = _build_loader(stream_root, 'clean_speakers', max(eval_samples, 64), bs, workers, 42, noise_files, shuffle=False)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    stream_domains = [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]
    for rid, domain in enumerate(stream_domains):
        domain_name = f'LibriSpeech-{domain}'
        seed = 1000 + rid
        train_loader = _build_loader(stream_root, domain, train_samples, bs, workers, seed, noise_files, shuffle=True)
        eval_loader = _build_loader(stream_root, domain, eval_samples, bs, workers, seed + 13, noise_files, shuffle=False)
        before_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_before = _evaluate_wer(model, clear_guard_loader, device, vocab)
        t0 = time.time()
        monitor.start()
        _mmd_uda_adapt(model, train_loader, source_replay_iter, eval_loader, clear_guard_loader, device, vocab, steps, lr, lambda_mmd, gamma, last_n_layers, iter_eval_every, rid, domain_name, iteration_history)
        after_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_after = _evaluate_wer(model, clear_guard_loader, device, vocab)
        monitor.stop()
        res_m = monitor.summarize()
        row = {
            'round': rid,
            'target_domain': domain_name,
            'action': 'MMD-UDA',
            'action_steps': steps,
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
            'retraining_time_s': float(time.time() - t0),
            'noise_files': int(len(noise_files)),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {domain_name} action=MMD-UDA steps={steps} wer={before_wer:.4f}->{after_wer:.4f}')

    _write_outputs(log_dir, history, iteration_history, num_cycles, windows_per_domain, iter_eval_every, noise_root, {'mmd_steps': steps, 'mmd_lambda': lambda_mmd, 'mmd_gamma': gamma})


def _write_outputs(log_dir: str, history: List[Dict], iteration_history: List[Dict], num_cycles: int, windows_per_domain: int, iter_eval_every: int, noise_root: str, extra: Dict):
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
        **extra,
    }
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

