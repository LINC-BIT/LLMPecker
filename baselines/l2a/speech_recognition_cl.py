from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Tuple

import torch

from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.speech_recognition.cl_baselines import finalize_summary, freeze_last_n_encoder_layers, get_common_cfg, l2_anchor_loss, make_window_loaders, prepare_runtime, save_standard_outputs
from applications.speech_recognition.continual_speech import ctc_loss, encode_texts, evaluate_wer_and_uncertainty, forward_ctc
from applications.speech_recognition.audio_data import get_vocabulary

set_random_seed(1)
torch.set_num_threads(4)


def _classify_l2a_case(source_error: float, target_error: float, severity: float) -> Tuple[str, str, int, int]:
    src_th = float(os.environ.get('CL_L2A_SOURCE_DRIFT_TH', '0.22'))
    tgt_th = float(os.environ.get('CL_L2A_TARGET_DRIFT_TH', '0.22'))
    sev_th = float(os.environ.get('CL_L2A_SEVERITY_TH', '0.20'))
    source_drift = source_error >= src_th
    target_drift = target_error >= tgt_th or severity >= sev_th
    if source_drift and target_drift:
        case_name, action = 'case3_concurrent_drift', 'A3'
    elif source_drift:
        case_name, action = 'case1_source_drift', 'A2'
    elif target_drift:
        case_name, action = 'case2_target_drift', 'A2'
    else:
        case_name, action = 'case0_no_drift', 'A1'
    steps = {
        'A1': int(os.environ.get('CL_L2A_A1_STEPS', '8')),
        'A2': int(os.environ.get('CL_L2A_A2_STEPS', '16')),
        'A3': int(os.environ.get('CL_L2A_A3_STEPS', '32')),
    }[action]
    last_n = {
        'A1': int(os.environ.get('CL_L2A_A1_LAST_N', '1')),
        'A2': int(os.environ.get('CL_L2A_A2_LAST_N', '2')),
        'A3': int(os.environ.get('CL_L2A_A3_LAST_N', '4')),
    }[action]
    return case_name, action, steps, last_n


def _adapt(model, train_loader, eval_loader, guard_loader, device, vocab, source_iter, case_name: str, steps: int, last_n: int, lr: float, lambda_align: float, lambda_l2: float, anchor: Dict[str, torch.Tensor], iter_eval_every: int, round_id: int, domain_name: str, source_error: float, target_error: float, severity: float, iteration_history: List[Dict]):
    if steps <= 0:
        return
    freeze_last_n_encoder_layers(model, last_n)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    step = 0
    model.train()
    while step < steps:
        for batch in train_loader:
            xt = batch['audio'].to(device, non_blocking=True)
            xt_len = batch['audio_len'].to(device, non_blocking=True)
            yt, yt_len = encode_texts(batch['text'], vocab, device, model=model)
            lp_t, enc_t = forward_ctc(model, xt, xt_len)
            loss_t = ctc_loss(model, lp_t, enc_t, yt, yt_len)
            loss_s = torch.zeros((), device=device)
            if source_iter is not None:
                src = next(source_iter)
                xs = src['audio'].to(device, non_blocking=True)
                xs_len = src['audio_len'].to(device, non_blocking=True)
                ys, ys_len = encode_texts(src['text'], vocab, device, model=model)
                lp_s, enc_s = forward_ctc(model, xs, xs_len)
                loss_s = ctc_loss(model, lp_s, enc_s, ys, ys_len)
            loss_align = 0.5 * (loss_s + loss_t) if source_iter is not None else torch.zeros((), device=device)
            if case_name == 'case1_source_drift':
                loss = loss_s + lambda_align * loss_align
            elif case_name == 'case2_target_drift':
                loss = loss_t + lambda_align * loss_align
            elif case_name == 'case3_concurrent_drift':
                loss = loss_s + loss_t + lambda_align * loss_align
            else:
                loss = 0.5 * (loss_s + loss_t) + lambda_align * loss_align
            loss_l2 = l2_anchor_loss(model, anchor, device) if lambda_l2 > 0 else torch.zeros((), device=device)
            loss = loss + lambda_l2 * loss_l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % max(iter_eval_every, 1) == 0 or step == steps:
                it = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
                src_it = evaluate_wer_and_uncertainty(model, guard_loader, device, vocab)
                iteration_history.append({
                    'round': round_id,
                    'target_domain': domain_name,
                    'action': 'L2A',
                    'l2a_case': case_name,
                    'adapt_iter': step,
                    'source_error': source_error,
                    'target_error': target_error,
                    'severity': severity,
                    'loss_total': float(loss.detach().item()),
                    'loss_source': float(loss_s.detach().item()),
                    'loss_target': float(loss_t.detach().item()),
                    'loss_align': float(loss_align.detach().item()),
                    'loss_l2': float(loss_l2.detach().item()),
                    'iter_after_wer': float(it['wer']),
                    'iter_after_word_accuracy': float(it['word_accuracy']),
                    'iter_clear_after_wer': float(src_it['wer']),
                    'iter_clear_after_word_accuracy': float(src_it['word_accuracy']),
                    'rollback': 0,
                })
            if step >= steps:
                break


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_common_cfg()
    cfg['workers'] = int(os.environ.get('CL_L2A_NUM_WORKERS', os.environ.get('CL_NUM_WORKERS', str(cfg['workers']))))
    cfg['out_tag'] = os.environ.get('CL_TAG', 'l2a-asr-cl')
    lr = float(os.environ.get('CL_L2A_LR', os.environ.get('CL_LR', '1e-5')))
    lambda_align = float(os.environ.get('CL_L2A_ALIGN_WEIGHT', '0.10'))
    lambda_l2 = float(os.environ.get('CL_LAMBDA_L2', '1e-4'))

    runtime = prepare_runtime(cfg, device, use_source_replay=True, caller_file=__file__)
    model = runtime['model']
    vocab = get_vocabulary(model)
    anchor = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    monitor = runtime['monitor']
    log_dir = runtime['log_dir']
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    for rid, domain in enumerate(runtime['stream_domains']):
        domain_name = 'LibriSpeech-%s' % domain
        train_loader, eval_loader, _detect_loader = make_window_loaders(cfg, domain, rid, runtime['noise_files'])
        before = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
        source_before = evaluate_wer_and_uncertainty(model, runtime['source_guard_loader'], device, vocab)
        source_error = float(source_before['wer'])
        target_error = float(before['wer'])
        severity = float(before['uncertainty'])
        case_name, action, steps, last_n = _classify_l2a_case(source_error, target_error, severity)
        iteration_history.append({
            'round': rid,
            'target_domain': domain_name,
            'action': 'L2A-%s' % action,
            'l2a_case': case_name,
            'adapt_iter': 0,
            'source_error': source_error,
            'target_error': target_error,
            'severity': severity,
            'iter_after_wer': float(before['wer']),
            'iter_after_word_accuracy': float(before['word_accuracy']),
            'iter_clear_after_wer': float(source_before['wer']),
            'iter_clear_after_word_accuracy': float(source_before['word_accuracy']),
            'rollback': 0,
        })
        t0 = time.time()
        monitor.start()
        _adapt(model, train_loader, eval_loader, runtime['source_guard_loader'], device, vocab, runtime['source_iter'], case_name, steps, last_n, lr, lambda_align, lambda_l2, anchor, cfg['iter_eval_every'], rid, domain_name, source_error, target_error, severity, iteration_history)
        after = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
        source_after = evaluate_wer_and_uncertainty(model, runtime['source_guard_loader'], device, vocab)
        monitor.stop()
        elapsed = time.time() - t0
        row = {
            'round': rid,
            'target_domain': domain_name,
            'action': 'L2A-%s' % action,
            'action_steps': int(steps),
            'before_wer': float(before['wer']),
            'after_wer': float(after['wer']),
            'delta_wer': float(after['wer'] - before['wer']),
            'before_word_accuracy': float(before['word_accuracy']),
            'after_word_accuracy': float(after['word_accuracy']),
            'clear_before_wer': float(source_before['wer']),
            'clear_after_wer': float(source_after['wer']),
            'clear_before_word_accuracy': float(source_before['word_accuracy']),
            'clear_after_word_accuracy': float(source_after['word_accuracy']),
            'rollback': 0,
            'retraining_time_s': float(elapsed),
            'l2a_case': case_name,
            'source_error': source_error,
            'target_error': target_error,
            'severity': severity,
            'uncertainty': float(before['uncertainty']),
            'selected_block_count': int(last_n),
            **monitor.summarize(),
        }
        history.append(row)
        logger.info('[round=%d] %s action=L2A-%s case=%s wer=%.4f->%.4f' % (rid, domain_name, action, case_name, before['wer'], after['wer']))
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg, extra={'l2a_align_weight': lambda_align}))

    summary = finalize_summary(history, iteration_history, cfg, extra={'l2a_align_weight': lambda_align})
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.')
    print('log_dir=%s' % log_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
