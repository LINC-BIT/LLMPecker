"""Prediction-period selection and block-grained schedule search."""

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class Window:
    start: int
    duration: int

    @property
    def end(self):
        return self.start + self.duration


@dataclass(frozen=True)
class BlockUpdate:
    block: str
    window: Window
    iterations: int
    compute: float
    memory_mb: float
    gain: np.ndarray


class BlockProfiles:
    """Phase-aligned marginal gains, throughput, and pairwise interactions."""

    def __init__(self, blocks, pairs, memory_mb, iterations_per_tick, compute):
        self.blocks = blocks
        self.pairs = pairs
        self.memory_mb = memory_mb
        self.iterations_per_tick = iterations_per_tick
        self.compute = compute

    def update(self, block, window, full_gain):
        count = min(len(self.blocks[block]), int(window.duration * self.iterations_per_tick[block]))
        if count == 0:
            return None
        gain = np.zeros_like(full_gain)
        for profile in self.blocks[block][:count]:
            remaining = len(full_gain) - window.end
            ratio = np.array([0.0 if value is None else value for value in profile["ratio"][:remaining]])
            fallback = np.asarray(profile["direct"][:remaining])
            valid = np.asarray([value is not None for value in profile["ratio"][:remaining]])
            gain[window.end:] += np.where(valid, ratio * full_gain[window.end:], fallback)
        return BlockUpdate(block, window, count, self.compute[block], self.memory_mb[block], gain)

    def interaction(self, left, right):
        first, second = sorted((left, right), key=lambda update: update.block)
        return self.pairs.get((first.block, second.block, first.iterations, second.iterations))


def longest_reliable_period(uncertainty, threshold, candidate_periods):
    uncertainty = np.asarray(uncertainty)
    periods = [
        period for period in candidate_periods
        if 0 < period <= len(uncertainty) and np.all(uncertainty[:period] <= threshold)
    ]
    return max(periods, default=0)


def search(candidates: Dict[str, Tuple[BlockUpdate, ...]], profiles: BlockProfiles,
           old, scaled, scaled_latency_s, memory_mb, latency_s, width):
    """Score a common deployment and charge inference degradation once per active tick."""
    if width < 1:
        raise ValueError("Beam width must be positive")

    def score(schedule):
        if not schedule:
            return 0.0
        compute = np.zeros(len(old))
        memory = np.zeros(len(old))
        for update in schedule:
            active = slice(update.window.start, update.window.end)
            compute[active] += update.compute
            memory[active] += update.memory_mb
        active = compute > 0
        if (np.any(compute > 1.0 + 1e-9) or np.any(memory > memory_mb)
                or np.any(np.asarray(scaled_latency_s)[active] > latency_s)):
            return None
        deploy = max(update.window.end for update in schedule)
        gain = sum(update.gain[deploy:].sum() for update in schedule)
        for a, b in combinations(schedule, 2):
            interaction = profiles.interaction(a, b)
            if interaction is not None:
                gain += np.asarray(interaction)[:len(old) - deploy].sum()
        return float(gain - (old[active] - scaled[active]).sum())

    beam = [(0.0, ())]
    for updates in candidates.values():
        expanded = []
        for value, schedule in beam:
            expanded.append((value, schedule))
            for update in updates:
                candidate = schedule + (update,)
                value = score(candidate)
                if value is not None:
                    expanded.append((value, candidate))
        beam = sorted(expanded, key=lambda item: item[0], reverse=True)[:width]
    return beam[0] if beam[0][0] > 0 else (0.0, ())
