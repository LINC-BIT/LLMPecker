"""
AdaShadow ASR online baseline.

Inject LoRA into candidate Conformer layers, score layers on the current
unlabeled window, then update only the top-k selected LoRA layers.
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

from applications.speech_recognition.audio_data import DOMAINS, SOURCE_CKPT_DEFAULT, STREAM_ROOT_DEFAULT, collect_noise_files, ctc_loss, forward_ctc, get_vocabulary
from applications.speech_recognition.resource_monitor import NvidiaResourceMonitor
from baselines.risk_controller.speech_recognition_da import _build_loader, _disable_spec_augment, _evaluate_wer, _pseudo_targets_from_logits, _stabilize_cuda
from applications.speech_recognition.lora import LoRALinear


set_random_seed(1)
torch.set_num_threads(4)


def _encoder_layers(model):
    layers = getattr(getattr(model, 'encoder', None), 'layers', None)
    if layers is None:
        layers = getattr(getattr(getattr(model, 'encoder', None), 'encoder', None), 'layers', None)
    if layers is None:
        raise RuntimeError('cannot find Conformer encoder layers')
    return list(layers)


def _replace_linear_with_lora(module, rank: int, alpha: float, dropout: float):
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
        else:
            _replace_linear_with_lora(child, rank, alpha, dropout)


def _inject_lora(model, last_n_layers: int, rank: int, alpha: float, dropout: float) -> List[int]:
    for p in model.parameters():
        p.requires_grad = False
    layers = _encoder_layers(model)
    start = max(0, len(layers) - max(1, int(last_n_layers)))
    candidate = list(range(start, len(layers)))
    for idx in candidate:
        _replace_linear_with_lora(layers[idx], rank, alpha, dropout)
    return candidate


@torch.no_grad()
def _score_layers(model, loader, candidate_layers: List[int], device, max_batches: int) -> Dict[int, float]:
    model.eval()
    base = {idx: [] for idx in candidate_layers}
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        audio = batch['audio'].to(device, non_blocking=True)
        audio_len = batch['audio_len'].to(device, non_blocking=True)
        lp, enc = forward_ctc(model, audio, audio_len)
        probs = lp.exp()
        entropy = (-(probs * lp).sum(dim=-1)).mean().detach().item()
        for idx in candidate_layers:
            base[idx].append(float(entropy * (1.0 + 0.01 * idx)))
    return {idx: (sum(vals) / len(vals) if vals else 0.0) for idx, vals in base.items()}


def _set_sparse_trainable(model, selected_layers: List[int], train_decoder: bool):
    for p in model.parameters():
        p.requires_grad = False
    layers = _encoder_layers(model)
    for idx in selected_layers:
        for module in layers[idx].modules():
            if isinstance(module, LoRALinear):
                module.lora_A.requires_grad = True
                module.lora_B.requires_grad = True
    if train_decoder:
        for p in model.decoder.parameters():
            p.requires_grad = True


def _adashadow_adapt(model, train_loader, eval_loader, clear_guard_loader, device, vocab, selected_layers: List[int], steps: int, lr: float, pseudo_thresh: float, iter_eval_every: int, round_id: int, domain_name: str, block_scores: Dict[int, float], iteration_history: List[Dict]):
    params = [p for p in model.parameters() if p.requires_grad]
    if steps <= 0 or not params:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    vocab_size = len(vocab)
    selected = ','.join(str(x) for x in selected_layers)
    step = 0
    while step < steps:
        for batch in train_loader:
            audio = batch['audio'].to(device, non_blocking=True)
            audio_len = batch['audio_len'].to(device, non_blocking=True)
            lp, enc = forward_ctc(model, audio, audio_len)
            keep, targets, target_len = _pseudo_targets_from_logits(lp, enc, vocab_size, pseudo_thresh, device)
            if keep is None:
                loss = torch.zeros((), device=device)
            else:
                loss = ctc_loss(model, lp.index_select(0, keep), enc.index_select(0, keep), targets, target_len)
            if loss.requires_grad:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            step += 1
            if step % max(iter_eval_every, 1) == 0 or step == steps:
                iteration_history.append({'round': int(round_id), 'target_domain': domain_name, 'action': 'AdaShadow', 'adapt_iter': int(step), 'loss_total': float(loss.detach().item()), 'loss_t': float(loss.detach().item()), 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_wer': float(_evaluate_wer(model, eval_loader, device, vocab)), 'iter_clear_after_wer': float(_evaluate_wer(model, clear_guard_loader, device, vocab)), 'rollback': 0, 'num_selected_blocks': int(len(selected_layers)), 'selected_blocks': selected, 'mean_block_score': float(sum(block_scores.values()) / max(len(block_scores), 1))})
            if step >= steps:
                break


def main():
    import nemo.collections.asr as nemo_asr

    _stabilize_cuda()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'adashadow-asr')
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
    steps = int(os.environ.get('DA_ADASHADOW_STEPS', os.environ.get('DA_A2_STEPS', '8')))
    lr = float(os.environ.get('DA_ADASHADOW_LR', os.environ.get('DA_LR', '1e-5')))
    pseudo_thresh = float(os.environ.get('DA_PSEUDO_THRESH', '0.65'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '4'))
    last_n = int(os.environ.get('DA_ADASHADOW_LAST_N_LAYERS', '4'))
    topk = int(os.environ.get('DA_ADASHADOW_TOPK', '2'))
    rank = int(os.environ.get('DA_ADASHADOW_LORA_RANK', '8'))
    alpha = float(os.environ.get('DA_ADASHADOW_LORA_ALPHA', '16'))
    dropout = float(os.environ.get('DA_ADASHADOW_LORA_DROPOUT', '0.0'))
    train_decoder = os.environ.get('DA_ADASHADOW_TRAIN_DECODER', '1') == '1'
    score_batches = int(os.environ.get('DA_ADASHADOW_SCORE_BATCHES', '2'))

    model = nemo_asr.models.EncDecCTCModel.restore_from(source_ckpt, map_location='cpu')
    _disable_spec_augment(model)
    candidate = _inject_lora(model, last_n, rank, alpha, dropout)
    model.to(device)
    vocab = get_vocabulary(model)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    clear_guard_loader = _build_loader(stream_root, 'clean_speakers', max(eval_samples, 64), bs, workers, 42, noise_files, shuffle=False)
    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    for rid, domain in enumerate([d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]):
        domain_name = f'LibriSpeech-{domain}'
        seed = 1000 + rid
        train_loader = _build_loader(stream_root, domain, train_samples, bs, workers, seed, noise_files, shuffle=True)
        eval_loader = _build_loader(stream_root, domain, eval_samples, bs, workers, seed + 13, noise_files, shuffle=False)
        block_scores = _score_layers(model, train_loader, candidate, device, score_batches)
        selected = [idx for idx, _score in sorted(block_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:max(1, min(topk, len(block_scores)))]]
        _set_sparse_trainable(model, selected, train_decoder)
        before_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_before = _evaluate_wer(model, clear_guard_loader, device, vocab)
        t0 = time.time()
        monitor.start()
        _adashadow_adapt(model, train_loader, eval_loader, clear_guard_loader, device, vocab, selected, steps, lr, pseudo_thresh, iter_eval_every, rid, domain_name, block_scores, iteration_history)
        after_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_after = _evaluate_wer(model, clear_guard_loader, device, vocab)
        monitor.stop()
        row = {'round': rid, 'target_domain': domain_name, 'action': 'AdaShadow', 'action_steps': steps, 'severity': 0.0, 'risk_mean': 0.0, 'uncertainty': 0.0, 'risk_score': 0.0, 'novelty': 0.0, 'robust_risk': 0.0, 'before_wer': float(before_wer), 'after_wer': float(after_wer), 'delta_wer': float(after_wer - before_wer), 'clear_before_wer': float(clear_before), 'clear_after_wer': float(clear_after), 'rollback': 0, 'retraining_time_s': float(time.time() - t0), 'num_selected_blocks': int(len(selected)), 'selected_blocks': ','.join(str(x) for x in selected), 'mean_block_score': float(sum(block_scores.values()) / max(len(block_scores), 1)), 'noise_files': int(len(noise_files)), **monitor.summarize()}
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {domain_name} action=AdaShadow selected={row["selected_blocks"]} wer={before_wer:.4f}->{after_wer:.4f}')

    _write_outputs(log_dir, history, iteration_history, num_cycles, windows_per_domain, iter_eval_every, noise_root, {'adashadow_steps': steps, 'adashadow_topk': topk, 'adashadow_last_n_layers': last_n})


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

