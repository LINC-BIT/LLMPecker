from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import torch

from utils.common.exp import get_res_save_dir

from applications.speech_recognition.continual_speech import (
    base_round_row,
    build_loader,
    build_source_guard_loader,
    build_source_replay_loader,
    build_stream_domains,
    collect_noise_files,
    evaluate_wer_and_uncertainty,
    finalize_summary,
    forward_ctc,
    get_common_cfg,
    load_source_model,
    save_standard_outputs,
)
from applications.speech_recognition.resource_monitor import NvidiaResourceMonitor


def infinite_iterator(loader):
    while True:
        for batch in loader:
            yield batch


def prepare_runtime(cfg: Dict, device: torch.device, use_source_replay: bool, caller_file: str) -> Dict:
    noise_files = collect_noise_files(cfg['noise_root'])
    model = load_source_model(cfg['source_ckpt'], device)
    source_guard_loader = build_source_guard_loader(
        cfg['stream_root'],
        max(cfg['eval_samples'], 64),
        cfg['batch_size'],
        cfg['workers'],
        42,
        noise_files,
    )
    source_iter = None
    if use_source_replay and int(cfg['source_replay_samples']) > 0:
        source_loader = build_source_replay_loader(
            cfg['stream_root'],
            cfg['source_replay_samples'],
            cfg['source_replay_batch'],
            cfg['workers'],
            2027,
            noise_files,
        )
        source_iter = infinite_iterator(source_loader)
    stream_domains = build_stream_domains(cfg['num_cycles'], cfg['windows_per_domain'], cfg['task_order'])
    monitor = NvidiaResourceMonitor(gpu_idx=cfg['gpu_idx'], interval_s=1.0)
    log_dir = get_res_save_dir(caller_file, tag=cfg['out_tag'])
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    return {
        'model': model,
        'noise_files': noise_files,
        'source_guard_loader': source_guard_loader,
        'source_iter': source_iter,
        'stream_domains': stream_domains,
        'monitor': monitor,
        'log_dir': log_dir,
    }


def make_window_loaders(cfg: Dict, domain: str, round_id: int, noise_files: List[str]):
    seed = 1000 + int(round_id)
    train_loader = build_loader(
        cfg['stream_root'],
        domain,
        cfg['train_samples'],
        cfg['batch_size'],
        cfg['workers'],
        seed,
        noise_files,
        shuffle=True,
        max_seconds=cfg['max_audio_seconds'],
    )
    eval_loader = build_loader(
        cfg['stream_root'],
        domain,
        cfg['eval_samples'],
        cfg['batch_size'],
        cfg['workers'],
        seed + 13,
        noise_files,
        shuffle=False,
        max_seconds=cfg['max_audio_seconds'],
    )
    detect_loader = build_loader(
        cfg['stream_root'],
        domain,
        cfg['train_samples'],
        cfg['batch_size'],
        cfg['workers'],
        seed,
        noise_files,
        shuffle=False,
        max_seconds=cfg['max_audio_seconds'],
    )
    return train_loader, eval_loader, detect_loader


def l2_anchor_loss(model, anchor: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    loss = torch.zeros((), device=device)
    for name, cur in model.named_parameters():
        if not cur.requires_grad:
            continue
        ref = anchor.get(name)
        if ref is None:
            continue
        ref = ref.to(device=device, dtype=cur.dtype)
        loss = loss + (cur - ref).pow(2).mean()
    return loss


def freeze_last_n_encoder_layers(model, last_n_layers: int, train_decoder: bool = True) -> None:
    for p in model.parameters():
        p.requires_grad = False
    if train_decoder and hasattr(model, 'decoder'):
        for p in model.decoder.parameters():
            p.requires_grad = True
    layers = getattr(getattr(model, 'encoder', None), 'layers', None)
    if layers is None:
        layers = getattr(getattr(getattr(model, 'encoder', None), 'encoder', None), 'layers', None)
    if layers is None:
        return
    for layer in list(layers)[-max(1, int(last_n_layers)) :]:
        for p in layer.parameters():
            p.requires_grad = True


def before_after_word_acc(stats: Dict[str, float]) -> float:
    return float(stats['word_accuracy'])


def window_repr(model, loader, device: torch.device, max_batches: int = 4) -> torch.Tensor:
    model.eval()
    rows = []
    with torch.no_grad():
        for bid, batch in enumerate(loader):
            if max_batches > 0 and bid >= int(max_batches):
                break
            audio = batch['audio'].to(device, non_blocking=True)
            audio_len = batch['audio_len'].to(device, non_blocking=True)
            log_probs, encoded_len = forward_ctc(model, audio, audio_len)
            probs = log_probs.exp()
            conf = probs.max(dim=-1).values.mean()
            ent = -(probs * log_probs).sum(dim=-1).mean()
            rows.append(
                torch.stack([
                    conf,
                    ent,
                    probs.mean(),
                    probs.std(unbiased=False),
                    encoded_len.float().mean() / 100.0,
                ])
            )
    if not rows:
        return torch.zeros(5, dtype=torch.float32)
    return torch.stack(rows).mean(dim=0).detach().cpu()
