from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Optional

import torch

from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.speech_recognition.cl_baselines import (
    before_after_word_acc,
    finalize_summary,
    freeze_last_n_encoder_layers,
    get_common_cfg,
    l2_anchor_loss,
    make_window_loaders,
    prepare_runtime,
    save_standard_outputs,
    window_repr,
)
from applications.speech_recognition.continual_speech import ctc_loss, encode_texts, evaluate_wer_and_uncertainty, forward_ctc
from applications.speech_recognition.audio_data import get_vocabulary

set_random_seed(1)
torch.set_num_threads(4)


def _action_name_from_strength(strength: float) -> str:
    if strength < 0.015:
        return 'A1'
    if strength < 0.040:
        return 'A2'
    return 'A3'


def _steps_for_action(action_name: str, base_steps: int) -> int:
    return {'A1': base_steps, 'A2': base_steps * 2, 'A3': base_steps * 4}[action_name]


def _layers_for_action(action_name: str, a1_last_n: int, a2_last_n: int, a3_last_n: int) -> int:
    return {'A1': a1_last_n, 'A2': a2_last_n, 'A3': a3_last_n}[action_name]


def _supervised_adapt(model, train_loader, eval_loader, guard_loader, device, vocab, source_iter, action_name: str, num_steps: int, last_n_layers: int, lr: float, lambda_src: float, lambda_l2: float, anchor: Dict[str, torch.Tensor], iter_eval_every: int, round_id: int, domain_name: str, delta_norm: float, iteration_history: List[Dict]):
    if num_steps <= 0:
        return
    freeze_last_n_encoder_layers(model, last_n_layers)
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
            if source_iter is not None and lambda_src > 0.0:
                src = next(source_iter)
                xs = src['audio'].to(device, non_blocking=True)
                xs_len = src['audio_len'].to(device, non_blocking=True)
                src_targets, src_target_len = encode_texts(src['text'], vocab, device, model=model)
                lp_s, enc_s = forward_ctc(model, xs, xs_len)
                loss_src = ctc_loss(model, lp_s, enc_s, src_targets, src_target_len)
            loss_l2 = l2_anchor_loss(model, anchor, device) if lambda_l2 > 0 else torch.zeros((), device=device)
            loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % max(iter_eval_every, 1) == 0 or step == num_steps:
                it = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
                it_guard = evaluate_wer_and_uncertainty(model, guard_loader, device, vocab)
                iteration_history.append({
                    'round': round_id,
                    'target_domain': domain_name,
                    'action': 'PROCEED-%s' % action_name,
                    'adapt_iter': step,
                    'robust_risk': delta_norm,
                    'loss_total': float(loss.detach().item()),
                    'loss_t': float(loss_t.detach().item()),
                    'loss_src': float(loss_src.detach().item()),
                    'loss_l2': float(loss_l2.detach().item()),
                    'iter_after_wer': float(it['wer']),
                    'iter_after_word_accuracy': float(it['word_accuracy']),
                    'iter_clear_after_wer': float(it_guard['wer']),
                    'iter_clear_after_word_accuracy': float(it_guard['word_accuracy']),
                    'rollback': 0,
                })
            if step >= num_steps:
                break


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_common_cfg()
    cfg['workers'] = int(os.environ.get('CL_PROCEED_NUM_WORKERS', os.environ.get('CL_NUM_WORKERS', str(cfg['workers']))))
    cfg['out_tag'] = os.environ.get('CL_TAG', 'proceed-asr-cl')
    lr = float(os.environ.get('CL_PROCEED_LR', os.environ.get('CL_LR', '1e-5')))
    lambda_src = float(os.environ.get('CL_LAMBDA_SRC', '0.35'))
    lambda_l2 = float(os.environ.get('CL_LAMBDA_L2', '1e-4'))
    feedback_batches = int(os.environ.get('CL_PROCEED_MAX_BATCHES', '4'))
    base_steps = int(os.environ.get('CL_PROCEED_FB_STEPS', '8'))
    a1_last_n = int(os.environ.get('CL_PROCEED_A1_LAST_N', '1'))
    a2_last_n = int(os.environ.get('CL_PROCEED_A2_LAST_N', '2'))
    a3_last_n = int(os.environ.get('CL_PROCEED_A3_LAST_N', '4'))

    runtime = prepare_runtime(cfg, device, use_source_replay=True, caller_file=__file__)
    model = runtime['model']
    vocab = get_vocabulary(model)
    anchor = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    monitor = runtime['monitor']
    log_dir = runtime['log_dir']
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    prev_repr: Optional[torch.Tensor] = None

    for rid, domain in enumerate(runtime['stream_domains']):
        domain_name = 'LibriSpeech-%s' % domain
        train_loader, eval_loader, detect_loader = make_window_loaders(cfg, domain, rid, runtime['noise_files'])
        before = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
        guard_before = evaluate_wer_and_uncertainty(model, runtime['source_guard_loader'], device, vocab)
        cur_repr = window_repr(model, detect_loader, device, max_batches=feedback_batches)
        delta_norm = 0.0
        action_name = 'A1'
        max_steps = 0
        last_n = a1_last_n
        if prev_repr is not None:
            delta = cur_repr - prev_repr
            delta_norm = float(torch.norm(delta).item() / max(math.sqrt(delta.numel()), 1.0))
            action_name = _action_name_from_strength(delta_norm)
            max_steps = _steps_for_action(action_name, base_steps)
            last_n = _layers_for_action(action_name, a1_last_n, a2_last_n, a3_last_n)

        iteration_history.append({
            'round': rid,
            'target_domain': domain_name,
            'action': 'PROCEED-%s' % action_name,
            'adapt_iter': 0,
            'robust_risk': delta_norm,
            'iter_after_wer': float(before['wer']),
            'iter_after_word_accuracy': float(before['word_accuracy']),
            'iter_clear_after_wer': float(guard_before['wer']),
            'iter_clear_after_word_accuracy': float(guard_before['word_accuracy']),
            'rollback': 0,
        })

        t0 = time.time()
        monitor.start()
        if prev_repr is not None and max_steps > 0:
            _supervised_adapt(model, train_loader, eval_loader, runtime['source_guard_loader'], device, vocab, runtime['source_iter'], action_name, max_steps, last_n, lr, lambda_src, lambda_l2, anchor, cfg['iter_eval_every'], rid, domain_name, delta_norm, iteration_history)
        after = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
        guard_after = evaluate_wer_and_uncertainty(model, runtime['source_guard_loader'], device, vocab)
        monitor.stop()
        elapsed = time.time() - t0
        row = {
            'round': rid,
            'target_domain': domain_name,
            'action': 'PROCEED-%s' % action_name,
            'action_steps': int(max_steps),
            'before_wer': float(before['wer']),
            'after_wer': float(after['wer']),
            'delta_wer': float(after['wer'] - before['wer']),
            'before_word_accuracy': float(before['word_accuracy']),
            'after_word_accuracy': float(after['word_accuracy']),
            'clear_before_wer': float(guard_before['wer']),
            'clear_after_wer': float(guard_after['wer']),
            'clear_before_word_accuracy': float(guard_before['word_accuracy']),
            'clear_after_word_accuracy': float(guard_after['word_accuracy']),
            'rollback': 0,
            'retraining_time_s': float(elapsed),
            'robust_risk': float(delta_norm),
            'risk_score': float(delta_norm),
            'uncertainty': float(before['uncertainty']),
            'severity': float(0.5 * delta_norm + 0.5 * before['uncertainty']),
            'selected_block_count': int(last_n),
            **monitor.summarize(),
        }
        history.append(row)
        logger.info('[round=%d] %s action=PROCEED-%s delta=%.4f wer=%.4f->%.4f' % (rid, domain_name, action_name, delta_norm, before['wer'], after['wer']))
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg, extra={'proceed_fb_steps': base_steps}))
        prev_repr = cur_repr

    summary = finalize_summary(history, iteration_history, cfg, extra={'proceed_fb_steps': base_steps})
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.')
    print('log_dir=%s' % log_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
