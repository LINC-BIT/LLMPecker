from __future__ import annotations

import json
import math
import os
import random
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset

from utils.paths import resolve_manifest_reference


STREAM_ROOT_DEFAULT = 'data/streams/librispeech'
BASE_NEMO_DEFAULT = 'checkpoints/backbones/conformer_l/stt_en_conformer_ctc_large.nemo'
SOURCE_CKPT_DEFAULT = 'checkpoints/speech_recognition/source_conformer_l.nemo'
DOMAINS = ['clean_speakers', 'speed_perturb', 'vehicle_noise', 'volume_shift']


def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                if "audio_filepath" in row:
                    row["audio_filepath"] = resolve_manifest_reference(row["audio_filepath"], path)
                rows.append(row)
    if not rows:
        raise RuntimeError(f'empty manifest: {path}')
    return rows


def sample_subset(dataset, n: int, seed: int):
    n = min(int(n), len(dataset))
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(dataset), size=n, replace=False).tolist()
    return Subset(dataset, idx)


def collect_noise_files(root: str) -> List[str]:
    if not root or not os.path.exists(root):
        return []
    exts = {'.wav', '.flac', '.ogg', '.mp3'}
    return [str(p) for p in Path(root).rglob('*') if p.suffix.lower() in exts]


def read_audio(path: str, target_sr: int = 16000) -> torch.Tensor:
    import soundfile as sf

    wav, sr = sf.read(path, dtype='float32', always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    x = torch.from_numpy(np.asarray(wav, dtype=np.float32))
    if sr != target_sr:
        x = F.interpolate(x.view(1, 1, -1), size=int(round(x.numel() * target_sr / sr)), mode='linear', align_corners=False).view(-1)
    return x.clamp(-1.0, 1.0)


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z' ]+", ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


class LibriSpeechStreamDataset(Dataset):
    def __init__(
        self,
        rows: List[Dict],
        domain: str,
        sample_rate: int = 16000,
        max_seconds: float = 18.0,
        noise_files: List[str] | None = None,
        seed: int = 1,
    ):
        self.rows = rows
        self.domain = domain
        self.sample_rate = int(sample_rate)
        self.max_len = int(float(max_seconds) * self.sample_rate)
        self.noise_files = noise_files or []
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.rows)

    def _speed(self, x: torch.Tensor, rate: float) -> torch.Tensor:
        n = max(8, int(round(x.numel() / rate)))
        y = F.interpolate(x.view(1, 1, -1), size=n, mode='linear', align_corners=False).view(-1)
        return y

    def _synthetic_vehicle_noise(self, n: int, idx: int) -> torch.Tensor:
        t = torch.arange(n, dtype=torch.float32) / float(self.sample_rate)
        hum = 0.35 * torch.sin(2.0 * math.pi * (55.0 + (idx % 4) * 12.0) * t)
        rumble = torch.randn(n, dtype=torch.float32)
        rumble = F.avg_pool1d(rumble.view(1, 1, -1), kernel_size=25, stride=1, padding=12).view(-1)
        return (hum + 0.65 * rumble).clamp(-1.0, 1.0)

    def _mix_vehicle_noise(self, x: torch.Tensor, idx: int) -> torch.Tensor:
        if self.noise_files:
            noise = read_audio(self.noise_files[idx % len(self.noise_files)], self.sample_rate)
            if noise.numel() < x.numel():
                reps = int(math.ceil(x.numel() / max(noise.numel(), 1)))
                noise = noise.repeat(reps)
            noise = noise[: x.numel()]
        else:
            noise = self._synthetic_vehicle_noise(x.numel(), idx)
        snr_db = float(os.environ.get('DA_VEHICLE_SNR_DB', '8.0'))
        sig = x.pow(2).mean().sqrt().clamp_min(1e-5)
        noi = noise.pow(2).mean().sqrt().clamp_min(1e-5)
        scale = sig / (noi * (10.0 ** (snr_db / 20.0)))
        return (x + noise * scale).clamp(-1.0, 1.0)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        x = read_audio(row['audio_filepath'], self.sample_rate)
        if x.numel() > self.max_len:
            x = x[: self.max_len]
        if self.domain == 'speed_perturb':
            rates = [float(v) for v in os.environ.get('DA_SPEED_RATES', '0.9,1.1,1.2').split(',')]
            x = self._speed(x, rates[idx % len(rates)])
        elif self.domain == 'vehicle_noise':
            x = self._mix_vehicle_noise(x, idx)
        elif self.domain == 'volume_shift':
            gains = [float(v) for v in os.environ.get('DA_VOLUME_GAINS', '0.5,1.6,2.0').split(',')]
            x = (x * gains[idx % len(gains)]).clamp(-1.0, 1.0)
        return {
            'audio': x.contiguous(),
            'audio_len': torch.tensor(x.numel(), dtype=torch.long),
            'text': normalize_text(row['text']),
            'utt_id': row.get('utt_id', str(idx)),
        }


def collate_audio(batch):
    max_len = max(int(b['audio_len']) for b in batch)
    audio = torch.zeros(len(batch), max_len, dtype=torch.float32)
    audio_len = torch.zeros(len(batch), dtype=torch.long)
    texts = []
    for i, b in enumerate(batch):
        n = int(b['audio_len'])
        audio[i, :n] = b['audio']
        audio_len[i] = n
        texts.append(b['text'])
    return {'audio': audio, 'audio_len': audio_len, 'text': texts}


def get_vocabulary(model) -> List[str]:
    vocab = getattr(getattr(model, 'decoder', None), 'vocabulary', None)
    if vocab is None:
        vocab = getattr(getattr(model, 'decoder', None), 'labels', None)
    if vocab is None:
        raise RuntimeError('cannot find CTC decoder vocabulary on NeMo model')
    return list(vocab)


def encode_texts(texts: List[str], vocab: List[str], device: torch.device, model=None):
    token_to_id = {c: i for i, c in enumerate(vocab)}
    rows = []
    for text in texts:
        norm = normalize_text(text)
        ids = None
        tokenizer = getattr(model, 'tokenizer', None) if model is not None else None
        if tokenizer is not None:
            try:
                ids = list(tokenizer.text_to_ids(norm))
            except Exception:
                ids = None
        if ids is None:
            ids = [token_to_id[c] for c in norm if c in token_to_id]
        if not ids:
            ids = [token_to_id.get(' ', 0)]
        rows.append([int(i) for i in ids])
    max_len = max(len(r) for r in rows)
    targets = torch.zeros((len(rows), max_len), dtype=torch.long, device=device)
    lengths = torch.tensor([len(r) for r in rows], dtype=torch.long, device=device)
    for i, row in enumerate(rows):
        targets[i, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)
    return targets, lengths


def forward_ctc(model, audio: torch.Tensor, audio_len: torch.Tensor):
    out = model(input_signal=audio, input_signal_length=audio_len)
    if isinstance(out, tuple):
        log_probs = out[0]
        encoded_len = out[1] if len(out) > 1 else torch.full((audio.shape[0],), log_probs.shape[1], device=audio.device, dtype=torch.long)
    else:
        log_probs = out
        encoded_len = torch.full((audio.shape[0],), log_probs.shape[1], device=audio.device, dtype=torch.long)
    return log_probs, encoded_len


def ctc_loss(model, log_probs, encoded_len, targets, target_len):
    if hasattr(model, 'loss'):
        return model.loss(log_probs=log_probs, targets=targets, input_lengths=encoded_len, target_lengths=target_len)
    return torch.nn.functional.ctc_loss(log_probs.transpose(0, 1), targets, encoded_len, target_len, blank=log_probs.shape[-1] - 1, zero_infinity=True)


def greedy_decode(log_probs, vocab: List[str], encoded_lengths=None) -> List[str]:
    blank = len(vocab)
    pred = log_probs.argmax(dim=-1).detach().cpu().tolist()
    hyps = []
    lengths = encoded_lengths.tolist() if encoded_lengths is not None else [len(seq) for seq in pred]
    for seq, length in zip(pred, lengths):
        chars = []
        prev = None
        for token in seq[:length]:
            if token != prev and token != blank and token < len(vocab):
                chars.append(vocab[token])
            prev = token
        hyps.append(normalize_text(''.join(chars).replace('|', ' ').replace('▁', ' ')))
    return hyps


def word_error_rate(refs: List[str], hyps: List[str]) -> float:
    try:
        import jiwer

        return float(jiwer.wer(refs, hyps))
    except Exception:
        total = 0
        dist = 0
        for ref, hyp in zip(refs, hyps):
            r = ref.split()
            h = hyp.split()
            total += len(r)
            dp = list(range(len(h) + 1))
            for i, rw in enumerate(r, 1):
                ndp = [i] + [0] * len(h)
                for j, hw in enumerate(h, 1):
                    ndp[j] = min(dp[j] + 1, ndp[j - 1] + 1, dp[j - 1] + (rw != hw))
                dp = ndp
            dist += dp[-1]
        return float(dist / max(total, 1))


def freeze_for_action(model, action_name: str):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.decoder.parameters():
        p.requires_grad = True
    if action_name == 'A1':
        return
    if action_name == 'A2':
        layers = getattr(getattr(model, 'encoder', None), 'layers', None) or getattr(getattr(model.encoder, 'encoder', None), 'layers', None)
        if layers is not None:
            for layer in list(layers)[-4:]:
                for p in layer.parameters():
                    p.requires_grad = True
    elif action_name == 'A3':
        for p in model.encoder.parameters():
            p.requires_grad = True

