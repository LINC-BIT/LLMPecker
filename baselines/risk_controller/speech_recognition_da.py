"""
Final ASR DA experiment (drift-prediction method).

Streaming domains:
  clean_speakers -> speed_perturb -> vehicle_noise -> volume_shift
"""

from __future__ import annotations

import csv
import json
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.speech_recognition.audio_data import (
    DOMAINS,
    SOURCE_CKPT_DEFAULT,
    STREAM_ROOT_DEFAULT,
    LibriSpeechStreamDataset,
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
from applications.speech_recognition.controller import ACTION_SPACE, DriftRiskController
from applications.speech_recognition.resource_monitor import NvidiaResourceMonitor


set_random_seed(1)
torch.set_num_threads(4)


def _stabilize_cuda():
    if os.environ.get('DA_DISABLE_CUDNN', '1') == '1':
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
    elif torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _disable_spec_augment(model):
    if os.environ.get('DA_DISABLE_SPEC_AUG', '1') == '1' and hasattr(model, 'spec_augmentation'):
        model.spec_augmentation = None


def _build_action_steps(action_name: str) -> int:
    table = {
        'A0': int(os.environ.get('DA_A0_STEPS', '0')),
        'A1': int(os.environ.get('DA_A1_STEPS', '8')),
        'A2': int(os.environ.get('DA_A2_STEPS', '16')),
        'A3': int(os.environ.get('DA_A3_STEPS', '32')),
    }
    return int(table[action_name])


def _build_loader(stream_root: str, domain: str, n_samples: int, bs: int, workers: int, seed: int, noise_files: List[str], shuffle: bool):
    rows = load_jsonl(os.path.join(stream_root, f'{domain}.jsonl'))
    ds = LibriSpeechStreamDataset(
        rows,
        domain=domain,
        max_seconds=float(os.environ.get('DA_MAX_AUDIO_SECONDS', '18')),
        noise_files=noise_files,
        seed=seed,
    )
    if n_samples > 0:
        ds = sample_subset(ds, n_samples, seed=seed)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, pin_memory=True, collate_fn=collate_audio)


def _build_source_replay_loader(stream_root: str, n_samples: int, bs: int, workers: int, seed: int):
    rows = load_jsonl(os.path.join(stream_root, 'source_train.jsonl'))
    ds = LibriSpeechStreamDataset(rows, domain='clean_speakers', max_seconds=float(os.environ.get('DA_MAX_AUDIO_SECONDS', '18')), seed=seed)
    ds = sample_subset(ds, n_samples, seed=seed)
    return DataLoader(ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True, collate_fn=collate_audio)


def _infinite_iterator(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def _evaluate_wer(model, loader: DataLoader, device: torch.device, vocab: List[str], max_batches: int = 0) -> float:
    model.eval()
    refs: List[str] = []
    hyps: List[str] = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches > 0 and i >= max_batches:
                break
            audio = batch['audio'].to(device, non_blocking=True)
            audio_len = batch['audio_len'].to(device, non_blocking=True)
            log_probs, encoded_lengths = forward_ctc(model, audio, audio_len)
            refs.extend(batch['text'])
            hyps.extend(greedy_decode(log_probs, vocab, encoded_lengths))
    return word_error_rate(refs, hyps)


def _pseudo_targets_from_logits(log_probs, encoded_len, vocab_size: int, pseudo_thresh: float, device: torch.device):
    probs = log_probs.exp()
    conf = probs.max(dim=-1).values
    pred = log_probs.argmax(dim=-1)
    blank = vocab_size
    targets = []
    lengths = []
    keep = []
    for b in range(pred.shape[0]):
        n = int(encoded_len[b].item())
        seq = pred[b, :n].detach().cpu().tolist()
        c = float(conf[b, :n].mean().detach().item())
        collapsed = []
        prev = None
        for token in seq:
            if token != prev and token != blank and token < vocab_size:
                collapsed.append(int(token))
            prev = token
        if collapsed and c >= pseudo_thresh:
            keep.append(b)
            targets.extend(collapsed)
            lengths.append(len(collapsed))
    if not keep:
        return None, None, None
    max_len = max(lengths)
    padded = torch.zeros((len(lengths), max_len), dtype=torch.long, device=device)
    offset = 0
    for i, length in enumerate(lengths):
        row = targets[offset: offset + length]
        padded[i, :length] = torch.tensor(row, dtype=torch.long, device=device)
        offset += length
    return (
        torch.tensor(keep, dtype=torch.long, device=device),
        padded,
        torch.tensor(lengths, dtype=torch.long, device=device),
    )


def _unsupervised_adapt(
    model,
    train_loader: DataLoader,
    device: torch.device,
    vocab: List[str],
    action_name: str,
    num_steps: int,
    lr: float,
    source_replay_iter,
    lambda_src: float,
    anchor_params: Dict[str, torch.Tensor],
    lambda_l2: float,
    pseudo_thresh: float,
    iter_eval_every: int,
    eval_loader: DataLoader,
    clear_guard_loader: DataLoader,
    round_id: int,
    domain_name: str,
    robust_risk: float,
    iteration_history: List[Dict],
):
    if action_name == 'A0' or num_steps <= 0:
        return
    freeze_for_action(model, action_name)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    step = 0
    vocab_size = len(vocab)
    while step < num_steps:
        for batch in train_loader:
            audio = batch['audio'].to(device, non_blocking=True)
            audio_len = batch['audio_len'].to(device, non_blocking=True)
            log_probs, encoded_len = forward_ctc(model, audio, audio_len)
            keep, pseudo_targets, pseudo_lens = _pseudo_targets_from_logits(log_probs, encoded_len, vocab_size, pseudo_thresh, device)
            if keep is None:
                loss_t = torch.zeros((), device=device)
            else:
                loss_t = ctc_loss(model, log_probs.index_select(0, keep), encoded_len.index_select(0, keep), pseudo_targets, pseudo_lens)

            loss_src = torch.zeros((), device=device)
            if source_replay_iter is not None and lambda_src > 0.0:
                src = next(source_replay_iter)
                xs = src['audio'].to(device, non_blocking=True)
                xs_len = src['audio_len'].to(device, non_blocking=True)
                targets, target_len = encode_texts(src['text'], vocab, device, model=model)
                lp_s, enc_s = forward_ctc(model, xs, xs_len)
                loss_src = ctc_loss(model, lp_s, enc_s, targets, target_len)

            loss_l2 = torch.zeros((), device=device)
            if lambda_l2 > 0.0:
                for n, p_cur in model.named_parameters():
                    if p_cur.requires_grad and n in anchor_params:
                        loss_l2 = loss_l2 + (p_cur - anchor_params[n]).pow(2).mean()

            loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
            if loss.requires_grad:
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
                        'action': action_name,
                        'adapt_iter': int(step),
                        'robust_risk': float(robust_risk),
                        'loss_total': float(loss.detach().item()),
                        'loss_t': float(loss_t.detach().item()),
                        'loss_src': float(loss_src.detach().item()),
                        'loss_l2': float(loss_l2.detach().item()),
                        'iter_after_wer': float(iter_after_wer),
                        'iter_clear_after_wer': float(iter_clear_after_wer),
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
    out_tag = os.environ.get('DA_TAG', 'final-da-asr')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '5'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '4'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '2'))
    train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '64'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '64'))
    lr = float(os.environ.get('DA_LR', '1e-5'))
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    stream_root = os.environ.get('DA_ASR_STREAM_ROOT', STREAM_ROOT_DEFAULT)
    noise_root = os.environ.get('DA_NOISE_ROOT', '')
    noise_files = collect_noise_files(noise_root)

    use_source_replay = os.environ.get('DA_USE_SOURCE_REPLAY', '1') == '1'
    source_replay_samples = int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '128'))
    source_replay_bs = int(os.environ.get('DA_SOURCE_REPLAY_BATCH', '2'))
    lambda_src = float(os.environ.get('DA_LAMBDA_SRC', '0.7'))
    lambda_l2 = float(os.environ.get('DA_LAMBDA_L2', '1e-4'))
    pseudo_thresh = float(os.environ.get('DA_PSEUDO_THRESH', '0.65'))
    clear_guard_max_drop = float(os.environ.get('DA_CLEAR_GUARD_MAX_WER_INCREASE', '0.03'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '4'))

    if not os.path.exists(source_ckpt):
        raise FileNotFoundError(f'Source ASR checkpoint not found: {source_ckpt}')
    model = nemo_asr.models.EncDecCTCModel.restore_from(source_ckpt, map_location='cpu')
    _disable_spec_augment(model)
    model.to(device)
    vocab = get_vocabulary(model)
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    controller = DriftRiskController()
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)

    log_dir = get_res_save_dir(__file__, tag=out_tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    prev_severity = 0.0
    rolling_fail = 0.0
    prev_action = 'A0'
    prev_delta_wer = 0.0

    source_replay_iter = None
    if use_source_replay:
        src_loader = _build_source_replay_loader(stream_root, source_replay_samples, source_replay_bs, workers, 2027)
        source_replay_iter = _infinite_iterator(src_loader)

    clear_guard_loader = _build_loader(stream_root, 'clean_speakers', int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', str(max(eval_samples, 64)))), bs, workers, 42, noise_files, shuffle=False)

    stream_domains: List[str] = []
    for _ in range(num_cycles):
        for d in DOMAINS:
            for _w in range(windows_per_domain):
                stream_domains.append(d)

    for rid, domain in enumerate(stream_domains):
        domain_name = f'LibriSpeech-{domain}'
        seed = 1000 + rid
        train_loader = _build_loader(stream_root, domain, train_samples, bs, workers, seed, noise_files, shuffle=True)
        eval_loader = _build_loader(stream_root, domain, eval_samples, bs, workers, seed + 13, noise_files, shuffle=False)

        severity = controller.estimate_severity(domain_name)
        drift_slope = severity - prev_severity
        gpu_load = history[-1]['avg_gpu_util'] / 100.0 if history else 0.15
        mu, unc, risk = controller.predict_risk(severity, drift_slope, rolling_fail, gpu_load)
        novelty = controller.estimate_novelty(domain_name, unc)
        robust_risk = controller.robust_risk(risk, novelty)
        action = controller.select_action(robust_risk)
        if prev_action == 'A3' and prev_delta_wer > 0:
            action = ACTION_SPACE['A2']
        if robust_risk < float(os.environ.get('DA_LOW_RISK_TH', '2.0')) and action.name == 'A3':
            action = ACTION_SPACE['A2']
        action_steps = _build_action_steps(action.name)

        before_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_before = _evaluate_wer(model, clear_guard_loader, device, vocab)
        pre_state = deepcopy(model.state_dict())
        t0 = time.time()
        monitor.start()
        iteration_history.append(
            {
                'round': int(rid),
                'target_domain': domain_name,
                'action': action.name,
                'adapt_iter': 0,
                'robust_risk': float(robust_risk),
                'loss_total': 0.0,
                'loss_t': 0.0,
                'loss_src': 0.0,
                'loss_l2': 0.0,
                'iter_after_wer': float(before_wer),
                'iter_clear_after_wer': float(clear_before),
                'rollback': 0,
            }
        )
        _unsupervised_adapt(
            model=model,
            train_loader=train_loader,
            device=device,
            vocab=vocab,
            action_name=action.name,
            num_steps=action_steps,
            lr=lr,
            source_replay_iter=source_replay_iter,
            lambda_src=lambda_src,
            anchor_params=anchor_params,
            lambda_l2=lambda_l2,
            pseudo_thresh=pseudo_thresh,
            iter_eval_every=iter_eval_every,
            eval_loader=eval_loader,
            clear_guard_loader=clear_guard_loader,
            round_id=rid,
            domain_name=domain_name,
            robust_risk=robust_risk,
            iteration_history=iteration_history,
        )
        after_wer = _evaluate_wer(model, eval_loader, device, vocab)
        clear_after = _evaluate_wer(model, clear_guard_loader, device, vocab)
        rollback = 0
        if clear_after > clear_before + clear_guard_max_drop:
            model.load_state_dict(pre_state)
            after_wer = _evaluate_wer(model, eval_loader, device, vocab)
            clear_after = _evaluate_wer(model, clear_guard_loader, device, vocab)
            rollback = 1
            iteration_history.append(
                {
                    'round': int(rid),
                    'target_domain': domain_name,
                    'action': action.name,
                    'adapt_iter': -1,
                    'robust_risk': float(robust_risk),
                    'loss_total': 0.0,
                    'loss_t': 0.0,
                    'loss_src': 0.0,
                    'loss_l2': 0.0,
                    'iter_after_wer': float(after_wer),
                    'iter_clear_after_wer': float(clear_after),
                    'rollback': 1,
                }
            )
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()
        delta_wer = after_wer - before_wer
        fail = min(1.0, max(0.0, after_wer))
        rolling_fail = 0.7 * rolling_fail + 0.3 * fail
        prev_severity = severity

        row = {
            'round': rid,
            'target_domain': domain_name,
            'action': action.name,
            'action_steps': action_steps,
            'severity': severity,
            'risk_mean': mu,
            'uncertainty': unc,
            'risk_score': risk,
            'novelty': novelty,
            'robust_risk': robust_risk,
            'before_wer': float(before_wer),
            'after_wer': float(after_wer),
            'delta_wer': float(delta_wer),
            'clear_before_wer': float(clear_before),
            'clear_after_wer': float(clear_after),
            'rollback': rollback,
            'retraining_time_s': float(elapsed),
            'noise_files': int(len(noise_files)),
            **res_m,
        }
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(
            f"[round={rid}] {domain_name} action={action.name} steps={action_steps} "
            f"wer={before_wer:.4f}->{after_wer:.4f}"
        )
        prev_action = action.name
        prev_delta_wer = float(delta_wer)

    if history:
        with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    if iteration_history:
        with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys()))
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
        'noise_files': int(len(noise_files)),
        'noise_root': noise_root,
    }
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

