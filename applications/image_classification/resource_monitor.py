from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass
from typing import List


@dataclass
class Sample:
    power_w: float
    mem_mb: float
    util: float
    ts: float


class NvidiaResourceMonitor:
    """
    Poll GPU metrics with nvidia-smi and estimate:
      - avg/max memory
      - avg utilization
      - energy (J) by integrating power over time.
    """

    def __init__(self, gpu_idx: int = 0, interval_s: float = 1.0):
        self.gpu_idx = gpu_idx
        self.interval_s = interval_s
        self.samples: List[Sample] = []
        self._stop = threading.Event()
        self._thread = None

    def _poll_once(self):
        cmd = [
            'nvidia-smi',
            f'--id={self.gpu_idx}',
            '--query-gpu=power.draw,memory.used,utilization.gpu',
            '--format=csv,noheader,nounits',
        ]
        out = subprocess.check_output(cmd, text=True).strip()
        # power, mem, util
        power, mem, util = [x.strip() for x in out.split(',')]
        return float(power), float(mem), float(util)

    def _loop(self):
        while not self._stop.is_set():
            try:
                p, m, u = self._poll_once()
                self.samples.append(Sample(power_w=p, mem_mb=m, util=u, ts=time.time()))
            except Exception:
                # keep monitor robust
                pass
            time.sleep(self.interval_s)

    def start(self):
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def summarize(self):
        if len(self.samples) < 2:
            return {
                'avg_gpu_mem_mb': 0.0,
                'max_gpu_mem_mb': 0.0,
                'avg_gpu_util': 0.0,
                'energy_j': 0.0,
            }
        mem = [s.mem_mb for s in self.samples]
        util = [s.util for s in self.samples]
        energy = 0.0
        for i in range(1, len(self.samples)):
            dt = max(0.0, self.samples[i].ts - self.samples[i - 1].ts)
            power = 0.5 * (self.samples[i].power_w + self.samples[i - 1].power_w)
            energy += power * dt
        return {
            'avg_gpu_mem_mb': float(sum(mem) / len(mem)),
            'max_gpu_mem_mb': float(max(mem)),
            'avg_gpu_util': float(sum(util) / len(util)),
            'energy_j': float(energy),
        }
