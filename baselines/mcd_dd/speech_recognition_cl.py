from __future__ import annotations

import json
import os
import time
from collections import deque
from typing import Deque, Dict, List

import torch

from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.speech_recognition.cl_baselines import finalize_summary, freeze_last_n_encoder_layers, get_common_cfg, l2_anchor_loss, make_window_loaders, prepare_runtime, save_standard_outputs, window_repr
from applications.speech_recognition.continual_speech import ctc_loss, encode_texts, evaluate_wer_and_uncertainty, forward_ctc
from applications.speech_recognition.audio_data import get_vocabulary

set_random_seed(1)
torch.set_num_threads(4)


def _adapt(model, train_loader, eval_loader, guard_loader, device, vocab, source_iter, steps: int, lr: float, lambda_src: float, lambda_l2: float, anchor: Dict[str, torch.Tensor], last_n: int, iter_eval_every: int, round_id: int, domain_name: str, discrepancy: float, iteration_history: List[Dict]):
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
            audio = batch['audio'].to(device, non_blocking=True)
            audio_len = batch['audio_len'].to(device, non_blocking=True)
            targets, target_len = encode_texts(batch['text'], vocab, device, model=model)
            log_probs, encoded_len = forward_ctc(model, audio, audio_len)
            loss_t = ctc_loss(model, log_probs, encoded_len, targets, target_len)
            loss_src = torch.zeros((), device=device)
            if source_iter is not None and lambda_src > 0:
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
            if step % max(iter_eval_every, 1) == 0 or step == steps:
                it = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
                it_guard = evaluate_wer_and_uncertainty(model, guard_loader, device, vocab)
                iteration_history.append({
                    'round': round_id,
                    'target_domain': domain_name,
                    'action': 'MCD-DD',
                    'adapt_iter': step,
                    'mcd_score': discrepancy,
                    'robust_risk': discrepancy,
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
            if step >= steps:
                break


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_common_cfg()
    cfg['workers'] = int(os.environ.get('CL_MCDDD_NUM_WORKERS', os.environ.get('CL_NUM_WORKERS', str(cfg['workers']))))
    cfg['out_tag'] = os.environ.get('CL_TAG', 'mcddd-asr-cl')
    lr = float(os.environ.get('CL_MCDDD_LR', os.environ.get('CL_LR', '1e-5')))
    steps = int(os.environ.get('CL_MCDDD_STEPS', os.environ.get('CL_A2_STEPS', '16')))
    lambda_src = float(os.environ.get('CL_LAMBDA_SRC', '0.35'))
    lambda_l2 = float(os.environ.get('CL_LAMBDA_L2', '1e-4'))
    feature_batches = int(os.environ.get('CL_MCDDD_FEATURE_BATCHES', '4'))
    history_windows = int(os.environ.get('CL_MCDDD_HISTORY_WINDOWS', '3'))
    trigger_th = float(os.environ.get('CL_MCDDD_TRIGGER_TH', '0.08'))
    last_n = int(os.environ.get('CL_MCDDD_LAST_N', '2'))

    runtime = prepare_runtime(cfg, device, use_source_replay=True, caller_file=__file__)
    model = runtime['model']
    vocab = get_vocabulary(model)
    anchor = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    feature_history: Deque[torch.Tensor] = deque(maxlen=history_windows)
    monitor = runtime['monitor']
    log_dir = runtime['log_dir']
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    for rid, domain in enumerate(runtime['stream_domains']):
        domain_name = 'LibriSpeech-%s' % domain
        train_loader, eval_loader, detect_loader = make_window_loaders(cfg, domain, rid, runtime['noise_files'])
        before = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
        guard_before = evaluate_wer_and_uncertainty(model, runtime['source_guard_loader'], device, vocab)
        centroid = window_repr(model, detect_loader, device, max_batches=feature_batches).view(1, -1)
        discrepancy = 0.0
        if feature_history:
            discrepancy = max(float(torch.norm(centroid - h, dim=1).mean().item()) for h in feature_history)
        feature_history.append(centroid)
        trigger = discrepancy > trigger_th and len(feature_history) >= history_windows
        iteration_history.append({
            'round': rid,
            'target_domain': domain_name,
            'action': 'MCD-DD',
            'adapt_iter': 0,
            'robust_risk': discrepancy,
            'mcd_score': discrepancy,
            'drift_detected': int(trigger),
            'iter_after_wer': float(before['wer']),
            'iter_after_word_accuracy': float(before['word_accuracy']),
            'iter_clear_after_wer': float(guard_before['wer']),
            'iter_clear_after_word_accuracy': float(guard_before['word_accuracy']),
            'rollback': 0,
        })
        t0 = time.time()
        monitor.start()
        if trigger:
            _adapt(model, train_loader, eval_loader, runtime['source_guard_loader'], device, vocab, runtime['source_iter'], steps, lr, lambda_src, lambda_l2, anchor, last_n, cfg['iter_eval_every'], rid, domain_name, discrepancy, iteration_history)
        after = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
        guard_after = evaluate_wer_and_uncertainty(model, runtime['source_guard_loader'], device, vocab)
        monitor.stop()
        elapsed = time.time() - t0
        row = {
            'round': rid,
            'target_domain': domain_name,
            'action': 'MCD-DD',
            'action_steps': int(steps if trigger else 0),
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
            'trigger': int(trigger),
            'drift_detected': int(trigger),
            'mcd_score': float(discrepancy),
            'risk_score': float(discrepancy),
            'robust_risk': float(discrepancy),
            'uncertainty': float(before['uncertainty']),
            'severity': float(before['uncertainty'] + discrepancy),
            'selected_block_count': int(last_n),
            **monitor.summarize(),
        }
        history.append(row)
        logger.info('[round=%d] %s action=MCD-DD trigger=%d score=%.4f wer=%.4f->%.4f' % (rid, domain_name, int(trigger), discrepancy, before['wer'], after['wer']))
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg, extra={'mcddd_last_n': last_n}))

    summary = finalize_summary(history, iteration_history, cfg, extra={'mcddd_last_n': last_n})
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.')
    print('log_dir=%s' % log_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
