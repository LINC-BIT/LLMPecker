from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import torch
from torch import nn

from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.speech_recognition.cl_baselines import finalize_summary, get_common_cfg, make_window_loaders, prepare_runtime, save_standard_outputs
from applications.speech_recognition.continual_speech import evaluate_wer_and_uncertainty, forward_ctc
from applications.speech_recognition.audio_data import get_vocabulary

set_random_seed(1)
torch.set_num_threads(4)


def _find_decoder_bias(model):
    candidates = []
    for module in model.decoder.modules():
        if isinstance(module, (nn.Linear, nn.Conv1d)) and module.bias is not None:
            candidates.append(module.bias)
    if not candidates:
        raise RuntimeError('PHT baseline cannot find a decoder bias tensor')
    return candidates[-1]


@torch.no_grad()
def _move_decoder_bias(model, train_loader, device, source_bias: torch.Tensor, step_size: float, max_shift: float, source_anchor: float):
    bias = _find_decoder_bias(model)
    counts = torch.zeros_like(bias.detach(), dtype=torch.float32, device=device)
    total_frames = 0
    model.eval()
    for batch in train_loader:
        audio = batch['audio'].to(device, non_blocking=True)
        audio_len = batch['audio_len'].to(device, non_blocking=True)
        log_probs, encoded_len = forward_ctc(model, audio, audio_len)
        pred = log_probs.argmax(dim=-1)
        for b in range(pred.shape[0]):
            n = int(encoded_len[b].item())
            vals = pred[b, :n]
            vals = vals[(vals >= 0) & (vals < counts.numel())]
            if vals.numel() > 0:
                counts.scatter_add_(0, vals, torch.ones_like(vals, dtype=torch.float32))
                total_frames += int(vals.numel())
    if total_frames <= 0:
        return {'pht_total_frames': 0, 'pht_mean_abs_bias_shift': 0.0}
    freq = (counts + 1.0) / float(total_frames + counts.numel())
    target = torch.log(freq)
    target = target - target.mean()
    delta = torch.clamp(step_size * target, min=-max_shift, max=max_shift)
    new_bias = bias.detach() + delta
    if source_anchor > 0:
        source = source_bias.to(device) if bias.numel() == source_bias.numel() else bias.detach()
        new_bias = (1.0 - source_anchor) * new_bias + source_anchor * source
    bias.copy_(new_bias)
    return {
        'pht_total_frames': int(total_frames),
        'pht_mean_abs_bias_shift': float(delta.abs().mean().item()),
        'pht_max_abs_bias_shift': float(delta.abs().max().item()),
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_common_cfg()
    cfg['workers'] = int(os.environ.get('CL_PHT_NUM_WORKERS', os.environ.get('CL_NUM_WORKERS', str(cfg['workers']))))
    cfg['out_tag'] = os.environ.get('CL_TAG', 'pht-asr-cl')
    step_size = float(os.environ.get('CL_PHT_STEP_SIZE', '0.05'))
    max_shift = float(os.environ.get('CL_PHT_MAX_BIAS_SHIFT', '0.25'))
    source_anchor = float(os.environ.get('CL_PHT_SOURCE_ANCHOR', '0.1'))

    runtime = prepare_runtime(cfg, device, use_source_replay=False, caller_file=__file__)
    model = runtime['model']
    vocab = get_vocabulary(model)
    source_bias = _find_decoder_bias(model).detach().clone().cpu()
    monitor = runtime['monitor']
    log_dir = runtime['log_dir']
    history: List[Dict] = []
    iteration_history: List[Dict] = []

    for rid, domain in enumerate(runtime['stream_domains']):
        domain_name = 'LibriSpeech-%s' % domain
        train_loader, eval_loader, _detect_loader = make_window_loaders(cfg, domain, rid, runtime['noise_files'])
        before = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
        guard_before = evaluate_wer_and_uncertainty(model, runtime['source_guard_loader'], device, vocab)
        iteration_history.append({
            'round': rid,
            'target_domain': domain_name,
            'action': 'PHT',
            'adapt_iter': 0,
            'iter_after_wer': float(before['wer']),
            'iter_after_word_accuracy': float(before['word_accuracy']),
            'iter_clear_after_wer': float(guard_before['wer']),
            'iter_clear_after_word_accuracy': float(guard_before['word_accuracy']),
            'rollback': 0,
        })
        t0 = time.time()
        monitor.start()
        info = _move_decoder_bias(model, train_loader, device, source_bias, step_size, max_shift, source_anchor)
        after = evaluate_wer_and_uncertainty(model, eval_loader, device, vocab)
        guard_after = evaluate_wer_and_uncertainty(model, runtime['source_guard_loader'], device, vocab)
        monitor.stop()
        elapsed = time.time() - t0
        iteration_history.append({
            'round': rid,
            'target_domain': domain_name,
            'action': 'PHT',
            'adapt_iter': 1,
            'iter_after_wer': float(after['wer']),
            'iter_after_word_accuracy': float(after['word_accuracy']),
            'iter_clear_after_wer': float(guard_after['wer']),
            'iter_clear_after_word_accuracy': float(guard_after['word_accuracy']),
            'rollback': 0,
            **info,
        })
        row = {
            'round': rid,
            'target_domain': domain_name,
            'action': 'PHT',
            'action_steps': 1,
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
            'severity': float(before['uncertainty']),
            'uncertainty': float(before['uncertainty']),
            **info,
            **monitor.summarize(),
        }
        history.append(row)
        logger.info('[round=%d] %s action=PHT wer=%.4f->%.4f' % (rid, domain_name, before['wer'], after['wer']))
        save_standard_outputs(log_dir, history, iteration_history, finalize_summary(history, iteration_history, cfg))

    summary = finalize_summary(history, iteration_history, cfg)
    save_standard_outputs(log_dir, history, iteration_history, summary)
    print('Experiment done.')
    print('log_dir=%s' % log_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
