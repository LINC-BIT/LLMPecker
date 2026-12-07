from __future__ import annotations

import json
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Set

import torch

from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.speech_recognition.continual_speech import (
    ACTION_SPACE,
    DriftRiskController,
    base_round_row,
    build_loader,
    build_source_guard_loader,
    build_source_replay_loader,
    build_stream_domains,
    collect_noise_files,
    ctc_loss,
    encode_texts,
    evaluate_wer_and_uncertainty,
    finalize_summary,
    freeze_for_action,
    get_common_cfg,
    load_source_model,
    save_standard_outputs,
    stabilize_cuda,
    forward_ctc,
)
from applications.speech_recognition.audio_data import get_vocabulary
from applications.speech_recognition.resource_monitor import NvidiaResourceMonitor


set_random_seed(1)
torch.set_num_threads(4)


def _build_action_steps(action_name: str) -> int:
    table = {
        'A0': int(os.environ.get('CL_A0_STEPS', '0')),
        'A1': int(os.environ.get('CL_A1_STEPS', '8')),
        'A2': int(os.environ.get('CL_A2_STEPS', '16')),
        'A3': int(os.environ.get('CL_A3_STEPS', '32')),
    }
    return int(table[action_name])




def _supervised_adapt(
    model,
    train_loader,
    device,
    vocab,
    action_name: str,
    num_steps: int,
    lr: float,
    source_replay_loader,
    source_replay_iter_ref,
    lambda_src: float,
    anchor_params: Dict[str, torch.Tensor],
    lambda_l2: float,
    iter_eval_every: int,
    eval_loader,
    clear_guard_loader,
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
    while step < num_steps:
        for batch in train_loader:
            audio = batch['audio'].to(device, non_blocking=True)
            audio_len = batch['audio_len'].to(device, non_blocking=True)
            targets, target_len = encode_texts(batch['text'], vocab, device, model=model)
            log_probs, encoded_len = forward_ctc(model, audio, audio_len)
            loss_t = ctc_loss(model, log_probs, encoded_len, targets, target_len)

            loss_src = torch.zeros((), device=device)
            if source_replay_loader is not None and lambda_src > 0.0:
                try:
                    src = next(source_replay_iter_ref['it'])
                except StopIteration:
                    source_replay_iter_ref['it'] = iter(source_replay_loader)
                    src = next(source_replay_iter_ref['it'])
                xs = src['audio'].to(device, non_blocking=True)
                xs_len = src['audio_len'].to(device, non_blocking=True)
                src_targets, src_target_len = encode_texts(src['text'], vocab, device, model=model)
                lp_s, enc_s = forward_ctc(model, xs, xs_len)
                loss_src = ctc_loss(model, lp_s, enc_s, src_targets, src_target_len)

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
                iter_after = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
                iter_clear = evaluate_wer_and_uncertainty(model, clear_guard_loader, device, vocab)
                iteration_history.append({
                    'round': int(round_id),
                    'target_domain': domain_name,
                    'action': action_name,
                    'adapt_iter': int(step),
                    'robust_risk': float(robust_risk),
                    'loss_total': float(loss.detach().item()),
                    'loss_t': float(loss_t.detach().item()),
                    'loss_src': float(loss_src.detach().item()),
                    'loss_l2': float(loss_l2.detach().item()),
                    'iter_after_wer': float(iter_after['wer']),
                    'iter_after_word_accuracy': float(iter_after['word_accuracy']),
                    'iter_clear_after_wer': float(iter_clear['wer']),
                    'iter_clear_after_word_accuracy': float(iter_clear['word_accuracy']),
                    'rollback': 0,
                })
            if step >= num_steps:
                break


def main():
    stabilize_cuda()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_common_cfg()
    out_tag = os.environ.get('CL_TAG', 'final-asr-cl')
    cfg['out_tag'] = out_tag
    gpu_idx = cfg['gpu_idx']
    noise_files = collect_noise_files(cfg['noise_root'])
    clear_guard_max_drop = cfg['clear_guard_max_drop']

    model = load_source_model(cfg['source_ckpt'], device)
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
    source_replay_loader = None
    source_replay_iter_ref = {'it': None}
    if int(cfg['source_replay_samples']) > 0:
        source_replay_loader = build_source_replay_loader(cfg['stream_root'], cfg['source_replay_samples'], cfg['source_replay_batch'], cfg['workers'], 2027, noise_files)
        source_replay_iter_ref['it'] = iter(source_replay_loader)
    clear_guard_loader = build_source_guard_loader(cfg['stream_root'], int(os.environ.get('CL_CLEAR_GUARD_SAMPLES', str(max(cfg['eval_samples'], 64)))), cfg['batch_size'], cfg['workers'], 42, noise_files)
    stream_domains = build_stream_domains(cfg['num_cycles'], cfg['windows_per_domain'], cfg['task_order'])
    seen_tasks: Set[str] = set()

    for rid, domain in enumerate(stream_domains):
        domain_name = f'LibriSpeech-{domain}'
        seed = 1000 + rid
        train_loader = build_loader(cfg['stream_root'], domain, cfg['train_samples'], cfg['batch_size'], cfg['workers'], seed, noise_files, shuffle=True, max_seconds=cfg['max_audio_seconds'])
        eval_loader = build_loader(cfg['stream_root'], domain, cfg['eval_samples'], cfg['batch_size'], cfg['workers'], seed + 13, noise_files, shuffle=False, max_seconds=cfg['max_audio_seconds'])

        before = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
        clear_before = evaluate_wer_and_uncertainty(model, clear_guard_loader, device, vocab)
        severity = controller.estimate_severity(domain_name)
        drift_slope = severity - prev_severity
        gpu_load = history[-1]['avg_gpu_util'] / 100.0 if history else 0.15
        mu, unc_pred, risk = controller.predict_risk(severity, drift_slope, rolling_fail, gpu_load)
        unc = 0.5 * float(unc_pred) + 0.5 * float(before['uncertainty'])
        risk = float(risk + 2.5 * max(0.0, float(before['uncertainty']) - 0.15))
        novelty = controller.estimate_novelty(domain_name, unc)
        robust_risk = controller.robust_risk(risk, novelty)
        action = controller.select_action(robust_risk)
        if prev_action == 'A3' and prev_delta_wer > 0:
            action = ACTION_SPACE['A2']
        if robust_risk < float(os.environ.get('CL_LOW_RISK_TH', '2.0')) and action.name == 'A3':
            action = ACTION_SPACE['A2']
        action_steps = _build_action_steps(action.name)
        pre_state = deepcopy(model.state_dict())

        iteration_history.append({
            'round': int(rid),
            'target_domain': domain_name,
            'action': action.name,
            'adapt_iter': 0,
            'robust_risk': float(robust_risk),
            'loss_total': 0.0,
            'loss_t': 0.0,
            'loss_src': 0.0,
            'loss_l2': 0.0,
            'iter_after_wer': float(before['wer']),
            'iter_after_word_accuracy': float(before['word_accuracy']),
            'iter_clear_after_wer': float(clear_before['wer']),
            'iter_clear_after_word_accuracy': float(clear_before['word_accuracy']),
            'rollback': 0,
        })

        t0 = time.time()
        monitor.start()
        _supervised_adapt(
            model=model,
            train_loader=train_loader,
            device=device,
            vocab=vocab,
            action_name=action.name,
            num_steps=action_steps,
            lr=cfg['lr'],
            source_replay_loader=source_replay_loader,
            source_replay_iter_ref=source_replay_iter_ref,
            lambda_src=cfg['lambda_src'],
            anchor_params=anchor_params,
            lambda_l2=cfg['lambda_l2'],
            iter_eval_every=cfg['iter_eval_every'],
            eval_loader=eval_loader,
            clear_guard_loader=clear_guard_loader,
            round_id=rid,
            domain_name=domain_name,
            robust_risk=robust_risk,
            iteration_history=iteration_history,
        )
        after = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
        clear_after = evaluate_wer_and_uncertainty(model, clear_guard_loader, device, vocab)
        rollback = 0
        if clear_after['wer'] > clear_before['wer'] + clear_guard_max_drop:
            model.load_state_dict(pre_state)
            after = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
            clear_after = evaluate_wer_and_uncertainty(model, clear_guard_loader, device, vocab)
            rollback = 1
            iteration_history.append({
                'round': int(rid),
                'target_domain': domain_name,
                'action': action.name,
                'adapt_iter': -1,
                'robust_risk': float(robust_risk),
                'loss_total': 0.0,
                'loss_t': 0.0,
                'loss_src': 0.0,
                'loss_l2': 0.0,
                'iter_after_wer': float(after['wer']),
                'iter_after_word_accuracy': float(after['word_accuracy']),
                'iter_clear_after_wer': float(clear_after['wer']),
                'iter_clear_after_word_accuracy': float(clear_after['word_accuracy']),
                'rollback': 1,
            })
        monitor.stop()
        elapsed = time.time() - t0
        res_m = monitor.summarize()
        delta_wer = float(after['wer'] - before['wer'])
        fail = min(1.0, max(0.0, float(after['wer'])))
        rolling_fail = 0.7 * rolling_fail + 0.3 * fail
        prev_severity = severity
        seen_tasks.add(domain)

        row = base_round_row(
            rid,
            domain_name,
            f'PROCEED-{action.name}',
            before['wer'],
            after['wer'],
            elapsed,
            res_m,
            action_steps=action_steps,
            clear_before_wer=clear_before['wer'],
            clear_after_wer=clear_after['wer'],
            severity=float(severity),
            risk_mean=float(mu),
            uncertainty=float(unc),
            risk_score=float(risk),
            novelty=float(novelty),
            robust_risk=float(robust_risk),
            rollback=rollback,
            noise_files=int(len(noise_files)),
        )
        history.append(row)
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg, extra={'noise_files': int(len(noise_files))}))
        logger.info(f'[round={rid}] {domain_name} action=PROCEED-{action.name} steps={action_steps} wer={before["wer"]:.4f}->{after["wer"]:.4f}')
        prev_action = action.name
        prev_delta_wer = float(delta_wer)

    summary = finalize_summary(history, iteration_history, cfg, extra={'noise_files': int(len(noise_files))})
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.')
    print(f'log_dir={log_dir}')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
