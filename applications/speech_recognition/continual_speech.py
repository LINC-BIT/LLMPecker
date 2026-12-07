from __future__ import annotations

import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.speech_recognition.controller import ACTION_SPACE, DriftRiskController
from applications.speech_recognition.audio_data import (
    BASE_NEMO_DEFAULT,
    DOMAINS,
    LibriSpeechStreamDataset,
    SOURCE_CKPT_DEFAULT,
    STREAM_ROOT_DEFAULT,
    collate_audio,
    collect_noise_files,
    ctc_loss,
    encode_texts,
    forward_ctc,
    freeze_for_action,
    get_vocabulary,
    greedy_decode,
    load_jsonl,
    sample_subset,
    word_error_rate,
)


DEFAULT_TASK_ORDER = list(DOMAINS)


def parse_task_order() -> List[str]:
    raw = os.environ.get('CL_TASK_ORDER', ','.join(DEFAULT_TASK_ORDER))
    order = [x.strip() for x in raw.split(',') if x.strip()]
    for task in order:
        if task not in DEFAULT_TASK_ORDER:
            raise ValueError(f'Unknown ASR CL task: {task}')
    return order


def build_stream_domains(num_cycles: int, windows_per_domain: int, task_order: Sequence[str]) -> List[str]:
    stream: List[str] = []
    for _ in range(int(num_cycles)):
        for task in task_order:
            for _ in range(int(windows_per_domain)):
                stream.append(task)
    return stream


def _sample_indices(total_n: int, n: int, seed: int) -> List[int]:
    n = min(int(n), int(total_n))
    rng = np.random.RandomState(seed)
    return rng.choice(total_n, size=n, replace=False).tolist()


def build_loader(
    stream_root: str,
    domain: str,
    n_samples: int,
    bs: int,
    workers: int,
    seed: int,
    noise_files: List[str],
    shuffle: bool,
    max_seconds: Optional[float] = None,
):
    rows = load_jsonl(os.path.join(stream_root, f'{domain}.jsonl'))
    ds = LibriSpeechStreamDataset(
        rows,
        domain=domain,
        max_seconds=float(max_seconds if max_seconds is not None else os.environ.get('CL_MAX_AUDIO_SECONDS', '12')),
        noise_files=noise_files,
        seed=seed,
    )
    if n_samples > 0:
        ds = sample_subset(ds, n_samples, seed=seed)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, pin_memory=True, collate_fn=collate_audio)


@torch.no_grad()
def evaluate_wer_and_uncertainty(model, loader: DataLoader, device: torch.device, vocab: List[str], max_batches: int = 0) -> Dict[str, float]:
    model.eval()
    refs: List[str] = []
    hyps: List[str] = []
    conf_sum = 0.0
    conf_count = 0
    for i, batch in enumerate(loader):
        if max_batches > 0 and i >= max_batches:
            break
        audio = batch['audio'].to(device, non_blocking=True)
        audio_len = batch['audio_len'].to(device, non_blocking=True)
        log_probs, encoded_lengths = forward_ctc(model, audio, audio_len)
        refs.extend(batch['text'])
        hyps.extend(greedy_decode(log_probs, vocab, encoded_lengths))
        probs = log_probs.exp()
        conf = probs.max(dim=-1).values
        conf_sum += float(conf.sum().item())
        conf_count += int(conf.numel())
    wer = word_error_rate(refs, hyps)
    mean_conf = conf_sum / max(conf_count, 1)
    return {
        'wer': float(wer),
        'uncertainty': float(1.0 - mean_conf),
        'word_accuracy': float(1.0 - wer),
    }


@torch.no_grad()
def evaluate_wer(model, loader: DataLoader, device: torch.device, vocab: List[str], max_batches: int = 0) -> float:
    return float(evaluate_wer_and_uncertainty(model, loader, device, vocab, max_batches=max_batches)['wer'])


def build_source_replay_loader(
    stream_root: str,
    n_samples: int,
    bs: int,
    workers: int,
    seed: int,
    noise_files: List[str],
):
    rows = load_jsonl(os.path.join(stream_root, 'source_train.jsonl'))
    ds = LibriSpeechStreamDataset(
        rows,
        domain='clean_speakers',
        max_seconds=float(os.environ.get('CL_MAX_AUDIO_SECONDS', '12')),
        noise_files=noise_files,
        seed=seed,
    )
    if n_samples > 0:
        ds = sample_subset(ds, n_samples, seed=seed)
    return DataLoader(ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True, collate_fn=collate_audio)


def build_source_guard_loader(
    stream_root: str,
    n_samples: int,
    bs: int,
    workers: int,
    seed: int,
    noise_files: List[str],
):
    return build_loader(stream_root, 'clean_speakers', n_samples, bs, workers, seed, noise_files, shuffle=False)


def stabilize_cuda() -> None:
    if os.environ.get('CL_DISABLE_CUDNN', '1') == '1':
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def disable_spec_augment(model) -> None:
    if os.environ.get('CL_DISABLE_SPEC_AUG', '1') == '1' and hasattr(model, 'spec_augmentation'):
        model.spec_augmentation = None


def load_source_model(source_ckpt: str, device: torch.device):
    import nemo.collections.asr as nemo_asr

    if not os.path.exists(source_ckpt):
        raise FileNotFoundError(
            f'Source ASR checkpoint not found: {source_ckpt}\n'
            'Please reuse the source checkpoint from asr_da or run source pretraining first.'
        )
    model = nemo_asr.models.EncDecCTCModel.restore_from(source_ckpt, map_location='cpu')
    disable_spec_augment(model)
    model.to(device)
    return model


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.scaling = float(alpha) / max(float(rank), 1.0)
        self.base = base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.zeros(self.rank, self.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=np.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return out + self.scaling * delta


def _replace_linear_with_lora(module: nn.Module, rank: int, alpha: float, dropout: float):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
        else:
            _replace_linear_with_lora(child, rank=rank, alpha=alpha, dropout=dropout)


def encoder_layers(model):
    layers = getattr(getattr(model, 'encoder', None), 'layers', None)
    if layers is None:
        layers = getattr(getattr(getattr(model, 'encoder', None), 'encoder', None), 'layers', None)
    if layers is None:
        raise RuntimeError('cannot find Conformer encoder layers for LoRA injection')
    return list(layers)


def inject_lora(model, last_n_layers: int, rank: int, alpha: float, dropout: float, train_decoder: bool = True):
    for p in model.parameters():
        p.requires_grad = False
    layers = encoder_layers(model)
    for layer in layers[-max(1, int(last_n_layers)):]:
        _replace_linear_with_lora(layer, rank=rank, alpha=alpha, dropout=dropout)
    if train_decoder:
        for p in model.decoder.parameters():
            p.requires_grad = True


def ordered_fieldnames(rows: List[Dict]) -> List[str]:
    seen = set()
    keys: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                keys.append(key)
    return keys


def write_dict_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=ordered_fieldnames(rows))
        writer.writeheader()
        writer.writerows(rows)


def save_standard_outputs(log_dir: str, history: List[Dict], iteration_history: List[Dict], summary: Dict) -> None:
    write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
    write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
    write_dict_csv(os.path.join(log_dir, 'round_metrics.csv'), history)
    write_dict_csv(os.path.join(log_dir, 'iteration_metrics.csv'), iteration_history)
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


def get_common_cfg() -> Dict:
    return {
        'gpu_idx': int(os.environ.get('CL_GPU_IDX', '0')),
        'out_tag': os.environ.get('CL_TAG', 'asr-cl'),
        'num_cycles': int(os.environ.get('CL_NUM_CYCLES', '5')),
        'windows_per_domain': int(os.environ.get('CL_WINDOWS_PER_DOMAIN', '2')),
        'batch_size': int(os.environ.get('CL_BATCH_SIZE', '4')),
        'workers': int(os.environ.get('CL_NUM_WORKERS', '2')),
        'train_samples': int(os.environ.get('CL_TRAIN_SAMPLES_PER_WINDOW', '64')),
        'eval_samples': int(os.environ.get('CL_EVAL_SAMPLES_PER_WINDOW', '64')),
        'source_replay_samples': int(os.environ.get('CL_SOURCE_REPLAY_SAMPLES', '128')),
        'source_replay_batch': int(os.environ.get('CL_SOURCE_REPLAY_BATCH', '2')),
        'iter_eval_every': int(os.environ.get('CL_ITER_EVAL_EVERY', '4')),
        'source_ckpt': os.environ.get('CL_SOURCE_CKPT', SOURCE_CKPT_DEFAULT),
        'stream_root': os.environ.get('CL_ASR_STREAM_ROOT', STREAM_ROOT_DEFAULT),
        'noise_root': os.environ.get('CL_NOISE_ROOT', ''),
        'max_audio_seconds': float(os.environ.get('CL_MAX_AUDIO_SECONDS', '12')),
        'clear_guard_max_drop': float(os.environ.get('CL_CLEAR_GUARD_MAX_WER_INCREASE', '0.03')),
        'lambda_src': float(os.environ.get('CL_LAMBDA_SRC', '0.7')),
        'lambda_l2': float(os.environ.get('CL_LAMBDA_L2', '1e-4')),
        'pseudo_thresh': float(os.environ.get('CL_PSEUDO_THRESH', '0.65')),
        'lr': float(os.environ.get('CL_LR', '1e-5')),
        'task_order': parse_task_order(),
    }


def base_round_row(
    round_id: int,
    domain_name: str,
    action: str,
    before_wer: float,
    after_wer: float,
    elapsed: float,
    resource_summary: Dict,
    action_steps: int = 0,
    rollback: int = 0,
    clear_before_wer: Optional[float] = None,
    clear_after_wer: Optional[float] = None,
    **extra,
) -> Dict:
    row = {
        'round': int(round_id),
        'target_domain': domain_name,
        'action': action,
        'action_steps': int(action_steps),
        'before_wer': float(before_wer),
        'after_wer': float(after_wer),
        'delta_wer': float(after_wer - before_wer),
        'before_word_accuracy': float(1.0 - before_wer),
        'after_word_accuracy': float(1.0 - after_wer),
        'clear_before_wer': float(before_wer if clear_before_wer is None else clear_before_wer),
        'clear_after_wer': float(after_wer if clear_after_wer is None else clear_after_wer),
        'clear_before_word_accuracy': float(1.0 - (before_wer if clear_before_wer is None else clear_before_wer)),
        'clear_after_word_accuracy': float(1.0 - (after_wer if clear_after_wer is None else clear_after_wer)),
        'rollback': int(rollback),
        'retraining_time_s': float(elapsed),
    }
    row.update(resource_summary)
    row.update(extra)
    return row


def finalize_summary(history: List[Dict], iteration_history: List[Dict], cfg: Dict, extra: Optional[Dict] = None) -> Dict:
    summary = {
        'num_rounds': len(history),
        'num_cycles': cfg['num_cycles'],
        'windows_per_domain': cfg['windows_per_domain'],
        'avg_before_wer': float(sum(h['before_wer'] for h in history) / max(len(history), 1)),
        'avg_after_wer': float(sum(h['after_wer'] for h in history) / max(len(history), 1)),
        'avg_delta_wer': float(sum(h['delta_wer'] for h in history) / max(len(history), 1)),
        'avg_before_word_accuracy': float(sum(h['before_word_accuracy'] for h in history) / max(len(history), 1)),
        'avg_after_word_accuracy': float(sum(h['after_word_accuracy'] for h in history) / max(len(history), 1)),
        'total_energy_j': float(sum(h.get('energy_j', 0.0) for h in history)),
        'avg_gpu_mem_mb': float(sum(h.get('avg_gpu_mem_mb', 0.0) for h in history) / max(len(history), 1)),
        'num_iteration_records': len(iteration_history),
        'iter_eval_every': int(cfg['iter_eval_every']),
        'noise_root': cfg['noise_root'],
    }
    if extra:
        summary.update(extra)
    return summary
