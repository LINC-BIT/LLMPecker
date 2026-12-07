"""Conformer block profiles and LibriSpeech online replay."""

from contextlib import contextmanager
import hashlib
import os
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from applications.speech_recognition.audio_data import (
    DOMAINS, LibriSpeechStreamDataset, collect_noise_files, collate_audio, ctc_loss,
    encode_texts, forward_ctc, get_vocabulary, greedy_decode, load_jsonl, word_error_rate,
)
from llmpecker.vision import BlockWorkload, PARTITIONS


def prepare_speech(root, domains, samples, batch_size, seed, phase, setting, device):
    manifests = {domain: load_jsonl(root / f"{domain}.jsonl") for domain in set(domains)}
    noise = collect_noise_files(os.environ.get(f"{setting.upper()}_NOISE_ROOT", ""))
    selected = {}
    for domain, rows in manifests.items():
        grouped = {}
        for row in rows:
            speaker = row["speaker"]
            digest = hashlib.sha256(speaker.encode()).digest()
            split = PARTITIONS[int.from_bytes(digest[:8], "big") % len(PARTITIONS)]
            if split.startswith(phase + "_"):
                grouped.setdefault(split, {}).setdefault(speaker, []).append(row)
        for i, split in enumerate(("train", "eval")):
            speakers = sorted(grouped.get(phase + "_" + split, {}))
            if setting == "cl":
                # Keep acoustic conditions tied to disjoint speaker groups.
                idx = DOMAINS.index(domain)
                speakers = speakers[idx::len(DOMAINS)]
            rows = [row for speaker in speakers for row in grouped[phase + "_" + split][speaker]]
            if not rows:
                raise ValueError(f"No speakers for {phase}/{split} in {domain}")
            selected[domain, i] = rows

    def batches(tick, split, include_labels=True):
        rows = selected[domains[tick], split]
        rng = np.random.default_rng(seed + 2 * tick + split)
        rows = [rows[i] for i in rng.choice(len(rows), min(samples, len(rows)), replace=False)]
        ds = LibriSpeechStreamDataset(rows, domains[tick], max_seconds=12.0, noise_files=noise,
                                    seed=seed + tick)
        output = []
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 2 * tick + split)
            for batch in DataLoader(ds, batch_size=batch_size, collate_fn=collate_audio):
                labels = batch["text"] if include_labels else None
                output.append(((batch["audio"], batch["audio_len"]), labels))
        return output

    return batches


class ConformerWorkload(BlockWorkload):
    def __init__(self, model, device, setting, block_limit, scaled_layers, lr):
        encoder = model.encoder.layers
        if not 0 < scaled_layers < len(encoder):
            raise ValueError("--scaled-layers must be less than the number of Conformer encoder blocks")
        self.scaled_layers = scaled_layers
        blocks = [(f"encoder.{i:02d}", block) for i, block in enumerate(encoder)]
        super().__init__(model, device, setting, blocks, block_limit, lr)
        self.blocks["decoder"] = model.decoder
        self.vocab = get_vocabulary(model)

    @contextmanager
    def inference_model(self, scaled):
        if not scaled:
            yield
            return
        encoder = self.model.encoder
        original = encoder.layers
        encoder.layers = nn.ModuleList(list(original)[:self.scaled_layers])
        try:
            yield
        finally:
            encoder.layers = original

    def forward(self, signals):
        audio, lengths = (signal.to(self.device) for signal in signals)
        return forward_ctc(self.model, audio, lengths)

    @torch.no_grad()
    def accuracy(self, batches, scaled=False, measure=False):
        self.model.eval()
        references, hypotheses = [], []
        elapsed = 0.0
        with self.inference_model(scaled):
            for signals, texts in batches:
                if measure:
                    self.synchronize()
                    start = time.perf_counter()
                log_probs, lengths = self.forward(signals)
                if measure:
                    self.synchronize()
                    elapsed = max(elapsed, time.perf_counter() - start)
                references.extend(texts)
                hypotheses.extend(greedy_decode(log_probs, self.vocab, lengths))
        return 1.0 - word_error_rate(references, hypotheses), elapsed

    @staticmethod
    def valid_frames(log_probs, lengths):
        return torch.arange(log_probs.shape[1], device=log_probs.device)[None, :] < lengths[:, None]

    @torch.no_grad()
    def observe(self, batches, tick, gpu_load):
        self.model.eval()
        rms, confidences = [], []
        for (audio, samples), _ in batches:
            rms.extend((audio.square().sum(dim=1) / samples.clamp_min(1)).sqrt().tolist())
            log_probs, lengths = self.forward((audio, samples))
            confidences.append(log_probs.exp().amax(dim=-1)[self.valid_frames(log_probs, lengths)])
        level = float(np.mean(rms))
        if self.reference is None:
            self.reference = level
        severity = abs(level - self.reference)
        slope = severity - (self.last_severity if self.last_severity is not None else severity)
        if self.last_severity is None or abs(slope) >= 0.025:
            self.drift_age = 0
            self.drift_start = tick
        else:
            self.drift_age += 1
        self.last_severity = severity
        confidence = float(torch.cat(confidences).mean().item())
        return [severity, slope, self.drift_start, self.drift_age, confidence, gpu_load]

    def training_loss(self, batch):
        signals, texts = batch
        log_probs, lengths = self.forward(signals)
        if self.setting == "da":
            lp = log_probs[self.valid_frames(log_probs, lengths)].float()
            return -(lp.exp() * lp).sum(-1).mean()
        if texts is None:
            raise ValueError("CL updates require available transcriptions")
        tokens, target_lengths = encode_texts(texts, self.vocab, self.device, model=self.model)
        return ctc_loss(self.model, log_probs, lengths, tokens, target_lengths)
