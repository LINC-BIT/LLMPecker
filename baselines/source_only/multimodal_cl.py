from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch

from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed
from applications.multimodal.cl_baselines import base_round_row, evaluate_metrics, finalize_summary, get_common_cfg, get_stream_events, make_window_loaders, prepare_runtime, save_standard_outputs
from applications.multimodal.crisismmd import set_seed
from applications.multimodal.resource_monitor import NvidiaResourceMonitor

set_random_seed(1); set_seed(1); torch.set_num_threads(4)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_common_cfg('CL')
    gpu_idx = int(os.environ.get('CL_GPU_IDX', os.environ.get('DA_GPU_IDX', '0')))
    out_tag = os.environ.get('CL_TAG', 'source-only-crisismmd-cl')
    runtime = prepare_runtime(cfg, device, use_source_replay=False)
    model = runtime['model']
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=out_tag); Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []; iteration_history: List[Dict] = []
    for rid, event in enumerate(get_stream_events(cfg['num_cycles'], cfg['windows_per_domain'], cfg['target_events'])):
        _train_loader, eval_loader, _train_rows, _eval_rows = make_window_loaders(runtime, cfg, event, rid, shuffle_train=False)
        t0 = time.time(); monitor.start()
        metrics = evaluate_metrics(model, eval_loader, device)
        guard = evaluate_metrics(model, runtime['source_guard_loader'], device)
        monitor.stop(); elapsed = time.time() - t0
        iteration_history.append({'round': rid, 'target_domain': f'CrisisMMD-{event}', 'action': 'Source-Only', 'adapt_iter': 0, 'iter_after_acc': metrics['acc'], 'iter_after_macro_f1': metrics['macro_f1'], 'iter_source_guard_acc': guard['acc'], 'rollback': 0})
        row = base_round_row(rid, event, 'Source-Only', metrics, metrics, elapsed, monitor.summarize(), action_steps=0, source_guard_after_acc=guard['acc'], rollback=0)
        history.append(row)
        logger.info(f"[round={rid}] CrisisMMD-{event} action=Source-Only acc={metrics['acc']:.4f} f1={metrics['macro_f1']:.4f}")
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg, 0))
    summary = finalize_summary(history, iteration_history, cfg, 0)
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
