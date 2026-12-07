"""
DDG-DA ASR online baseline.

The ASR version summarizes historical drift severity and proactively adapts on
source replay audio with synthetic drift strength. It logs the same DDG fields
used by the image-classification baseline: pred_strength and weight_entropy.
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
from applications.speech_recognition.controller import DriftRiskController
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


def _freeze_for_ddg(model, last_n_layers: int):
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


def _augment_audio(audio: torch.Tensor, pred_strength: float) -> torch.Tensor:
    if pred_strength <= 0:
        return audio
    gain = 1.0 + 0.4 * pred_strength
    noise = torch.randn_like(audio)
    if audio.shape[-1] > 16:
        noise = F.avg_pool1d(noise.unsqueeze(1), kernel_size=15, stride=1, padding=7).squeeze(1)
    sig = audio.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-5)
    noi = noise.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-5)
    noise = noise * (sig / noi) * (0.05 + 0.15 * pred_strength)
    return (audio * gain + noise).clamp(-1.0, 1.0)


def _ddg_adapt(
    model,
    replay_iter,
    eval_loader,
    clear_guard_loader,
    device,
    vocab,
    num_steps: int,
    lr: float,
    pred_strength: float,
    anchor_params: Dict[str, torch.Tensor],
    lambda_l2: float,
    last_n_layers: int,
    iter_eval_every: int,
    round_id: int,
    domain_name: str,
    weight_entropy: float,
    iteration_history: List[Dict],
):
    if num_steps <= 0:
        return
    _freeze_for_ddg(model, last_n_layers)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    step = 0
    while step < num_steps:
        batch = next(replay_iter)
        audio = batch['audio'].to(device, non_blocking=True)
        audio_len = batch['audio_len'].to(device, non_blocking=True)
        audio = _augment_audio(audio, pred_strength)
        targets, target_len = encode_texts(batch['text'], vocab, device, model=model)
        log_probs, encoded_len = forward_ctc(model, audio, audio_len)
        loss_src = ctc_loss(model, log_probs, encoded_len, targets, target_len)
        loss_l2 = torch.zeros((), device=device)
        if lambda_l2 > 0.0:
            for name, p_cur in model.named_parameters():
                if p_cur.requires_grad and name in anchor_params:
                    loss_l2 = loss_l2 + (p_cur - anchor_params[name]).pow(2).mean()
        loss = loss_src + lambda_l2 * loss_l2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        if step % max(iter_eval_every, 1) == 0 or step == num_steps:
            iter_after_wer = _evaluate_wer(model, eval_loader, device, vocab)
            iter_clear_after_wer = _evaluate_wer(model, clear_guard_loader, device, vocab)
            iteration_history.append(
                {
                    'round': int(round_id),
                    'target_domain': domain_name,
                    'action': 'DDG-DA',
                    'adapt_iter': int(step),
                    'pred_strength': float(pred_strength),
                    'weight_entropy': float(weight_entropy),
                    'loss_total': float(loss.detach().item()),
                    'loss_t': 0.0,
                    'loss_src': float(loss_src.detach().item()),
                    'loss_l2': float(loss_l2.detach().item()),
                    'iter_after_wer': float(iter_after_wer),
                    'iter_clear_after_wer': float(iter_clear_after_wer),
                    'rollback': 0,
                }
            )


def main():
    import nemo.collections.asr as nemo_asr

    _stabilize_cuda()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'ddg-asr')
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
    ddg_steps = int(os.environ.get('DA_DDG_STEPS', os.environ.get('DA_A2_STEPS', '8')))
    ddg_last_n_layers = int(os.environ.get('DA_DDG_LAST_N_LAYERS', '2'))
    source_replay_samples = int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '64'))
    source_replay_bs = int(os.environ.get('DA_SOURCE_REPLAY_BATCH', '1'))
    lambda_l2 = float(os.environ.get('DA_LAMBDA_L2', '1e-4'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '4'))
    clear_guard_max_increase = float(os.environ.get('DA_CLEAR_GUARD_MAX_WER_INCREASE', '0.03'))
    history_windows = int(os.environ.get('DA_DDG_HISTORY_WINDOWS', '4'))

    model = nemo_asr.models.EncDecCTCModel.restore_from(source_ckpt, map_location='cpu')
    _disable_spec_augment(model)
    model.to(device)
    vocab = get_vocabulary(model)
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    controller = DriftRiskController()
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    src_loader = _build_source_replay_loader(stream_root, source_replay_samples, source_replay_bs, workers, 2029)
    replay_iter = _infinite_iterator(src_loader)
    clear_guard_loader = _build_loader(stream_root, 'clean_speakers', max(eval_samples, 64), bs, workers, 42, noise_files, shuffle=False)

    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    concept_history: Deque[float] = deque(maxlen=history_windows)
    prev_severity = 0.0

    stream_domains = [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]
    for rid, domain in enumerate(stream_domains):
        domain_name = f'LibriSpeech-{domain}'
        seed = 1000 + rid
        eval_loader = _build_loader(stream_root, domain, eval_samples, bs, workers, seed + 13, noise_files, shuffle=False)
        severity = controller.estimate_severity(domain_name)
        drift_slope = severity - prev_severity
        hist_mean = sum(concept_history) / max(len(concept_history), 1) if concept_history else severity
        pred_strength = float(max(0.0, min(1.0, 0.5 * severity + 0.3 * abs(drift_slope) + 0.2 * hist_mean)))
        weight_entropy = float(max(0.0, min(1.0, 1.0 - abs(pred_strength - 0.5) * 2.0)))
        before_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_before = _evaluate_wer(model, clear_guard_loader, device, vocab)
        pre_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        t0 = time.time()
        monitor.start()
        _ddg_adapt(
            model=model,
            replay_iter=replay_iter,
            eval_loader=eval_loader,
            clear_guard_loader=clear_guard_loader,
            device=device,
            vocab=vocab,
            num_steps=ddg_steps,
            lr=lr,
            pred_strength=pred_strength,
            anchor_params=anchor_params,
            lambda_l2=lambda_l2,
            last_n_layers=ddg_last_n_layers,
            iter_eval_every=iter_eval_every,
            round_id=rid,
            domain_name=domain_name,
            weight_entropy=weight_entropy,
            iteration_history=iteration_history,
        )
        after_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_after = _evaluate_wer(model, clear_guard_loader, device, vocab)
        rollback = 0
        if clear_after > clear_before + clear_guard_max_increase:
            model.load_state_dict(pre_state)
            after_wer = _evaluate_wer(model, eval_loader, device, vocab)
            clear_after = _evaluate_wer(model, clear_guard_loader, device, vocab)
            rollback = 1
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()
        row = {
            'round': rid,
            'target_domain': domain_name,
            'action': 'DDG-DA',
            'action_steps': ddg_steps,
            'severity': float(severity),
            'risk_mean': float(pred_strength),
            'uncertainty': 0.0,
            'risk_score': float(pred_strength),
            'novelty': 0.0,
            'robust_risk': float(pred_strength),
            'pred_strength': float(pred_strength),
            'weight_entropy': float(weight_entropy),
            'before_wer': float(before_wer),
            'after_wer': float(after_wer),
            'delta_wer': float(after_wer - before_wer),
            'clear_before_wer': float(clear_before),
            'clear_after_wer': float(clear_after),
            'rollback': int(rollback),
            'retraining_time_s': float(elapsed),
            'noise_files': int(len(noise_files)),
            **res_m,
        }
        history.append(row)
        concept_history.append(severity)
        prev_severity = severity
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {domain_name} action=DDG-DA strength={pred_strength:.3f} wer={before_wer:.4f}->{after_wer:.4f}')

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
        'ddg_steps': int(ddg_steps),
        'ddg_last_n_layers': int(ddg_last_n_layers),
        'noise_files': int(len(noise_files)),
        'noise_root': noise_root,
    }
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

