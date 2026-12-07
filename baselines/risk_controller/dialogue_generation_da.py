from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.dialogue_generation.controller import ACTION_SPACE, DriftRiskController
from applications.dialogue_generation.multiwoz import BASE_MODEL_DEFAULT, DOMAINS, SOURCE_LORA_DEFAULT, STREAM_ROOT_DEFAULT, DialogueDataset, collate_dialogue, evaluate_dialogue, inject_lora, load_jsonl, load_lora_state, lora_state_dict, sample_subset, set_lora_trainable
from applications.dialogue_generation.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
torch.set_num_threads(4)


def _action_steps(name: str) -> int:
    return {'A0': int(os.environ.get('DA_A0_STEPS', '0')), 'A1': int(os.environ.get('DA_A1_STEPS', '8')), 'A2': int(os.environ.get('DA_A2_STEPS', '16')), 'A3': int(os.environ.get('DA_A3_STEPS', '32'))}[name]


def _load_model_tokenizer():
    base_model = os.environ.get('DA_BASE_MODEL', BASE_MODEL_DEFAULT)
    source_lora = os.environ.get('DA_SOURCE_LORA_CKPT', SOURCE_LORA_DEFAULT)
    rank = int(os.environ.get('DA_LORA_RANK', '8'))
    alpha = float(os.environ.get('DA_LORA_ALPHA', '16'))
    dropout = float(os.environ.get('DA_LORA_DROPOUT', '0.05'))
    targets = [x.strip() for x in os.environ.get('DA_LORA_TARGETS', 'q_proj,v_proj').split(',') if x.strip()]
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_model, local_files_only=True, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    inject_lora(model, targets, rank, alpha, dropout)
    load_lora_state(model, source_lora, strict=True)
    set_lora_trainable(model)
    return model, tokenizer


def _loader(stream_root, domain, n, bs, workers, seed, tokenizer, shuffle):
    rows = load_jsonl(os.path.join(stream_root, f'{domain}.jsonl'))
    if domain == 'source_train':
        rows = [row for row in rows if row.get('split', 'train') == 'train']
    ds = DialogueDataset(rows, tokenizer, max_length=int(os.environ.get('DA_MAX_SEQ_LEN', '512')))
    if n > 0:
        ds = sample_subset(ds, n, seed)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, collate_fn=lambda b: collate_dialogue(b, tokenizer.pad_token_id))


def _infinite(loader):
    while True:
        for b in loader:
            yield b


def _adapt(model, tokenizer, train_loader, source_iter, eval_loader, clear_loader, device, action_name, steps, lr, lambda_src, anchor, lambda_l2, iter_eval_every, round_id, domain_name, robust_risk, hist):
    if action_name == 'A0' or steps <= 0:
        return
    set_lora_trainable(model)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    step = 0
    while step < steps:
        for batch in train_loader:
            model.train()
            # Target responses are reserved for reporting. Minimize next-token
            # entropy at the end of each (left-padded) user prompt.
            prompts = tokenizer(batch['prompt'], padding=True, truncation=True,
                                max_length=int(os.environ.get('DA_MAX_PROMPT_TOKENS', '384')),
                                return_tensors='pt').to(device)
            logits = model(**prompts).logits[:, -1, :].float()
            log_probs = logits.log_softmax(dim=-1)
            loss_t = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
            loss_src = torch.zeros((), device=device)
            if source_iter is not None and lambda_src > 0:
                src = next(source_iter)
                out_s = model(input_ids=src['input_ids'].to(device), attention_mask=src['attention_mask'].to(device), labels=src['labels'].to(device))
                loss_src = out_s.loss
            loss_l2 = torch.zeros((), device=device)
            if lambda_l2 > 0:
                for n, p in model.named_parameters():
                    if p.requires_grad and n in anchor:
                        loss_l2 = loss_l2 + (p - anchor[n].to(device)).pow(2).mean()
            loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
            if step % max(iter_eval_every, 1) == 0 or step == steps:
                m = evaluate_dialogue(model, tokenizer, eval_loader, device, max_gen_batches=int(os.environ.get('DA_ITER_GEN_BATCHES', '0')))
                c = evaluate_dialogue(model, tokenizer, clear_loader, device, max_gen_batches=0)
                hist.append({'round': int(round_id), 'target_domain': domain_name, 'action': action_name, 'adapt_iter': int(step), 'robust_risk': float(robust_risk), 'loss_total': float(loss.detach().item()), 'loss_t': float(loss_t.detach().item()), 'loss_src': float(loss_src.detach().item()), 'loss_l2': float(loss_l2.detach().item()), 'iter_after_loss': m['eval_loss'], 'iter_after_ppl': m['eval_ppl'], 'iter_after_bleu': m['response_bleu'], 'iter_after_f1': m['response_f1'], 'iter_clear_after_loss': c['eval_loss'], 'rollback': 0})
            if step >= steps:
                break


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    tag = os.environ.get('DA_TAG', 'final-da-dg')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '5'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '1'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '0'))
    train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '32'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '32'))
    lr = float(os.environ.get('DA_LR', '1e-4'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '5'))
    lambda_src = float(os.environ.get('DA_LAMBDA_SRC', '0.5'))
    lambda_l2 = float(os.environ.get('DA_LAMBDA_L2', '1e-4'))
    clear_guard_max_loss_increase = float(os.environ.get('DA_CLEAR_GUARD_MAX_LOSS_INCREASE', '0.25'))
    gen_batches = int(os.environ.get('DA_EVAL_GEN_BATCHES', '-1'))
    stream_root = os.environ.get('DA_DG_STREAM_ROOT', STREAM_ROOT_DEFAULT)
    model, tokenizer = _load_model_tokenizer(); model.to(device)
    anchor = lora_state_dict(model)
    controller = DriftRiskController(); monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    source_iter = None
    if os.environ.get('DA_USE_SOURCE_REPLAY', '1') == '1':
        src_loader = _loader(stream_root, 'source_train', int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '128')), int(os.environ.get('DA_SOURCE_REPLAY_BATCH', '1')), workers, 2027, tokenizer, True)
        source_iter = _infinite(src_loader)
    log_dir = get_res_save_dir(__file__, tag=tag); Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []; iteration_history: List[Dict] = []
    clear_loader = _loader(stream_root, 'source_train', int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', str(max(eval_samples, 64)))), bs, workers, 42, tokenizer, False)
    prev_severity = 0.0; rolling_fail = 0.0; prev_action = 'A0'; prev_delta_loss = 0.0
    stream_domains = [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]
    for rid, domain in enumerate(stream_domains):
        domain_name = f'MultiWOZ-{domain}'; seed = 1000 + rid
        train_loader = _loader(stream_root, domain, train_samples, bs, workers, seed, tokenizer, True)
        eval_loader = _loader(stream_root, domain, eval_samples, bs, workers, seed + 13, tokenizer, False)
        severity = controller.estimate_severity(domain_name); drift_slope = severity - prev_severity; gpu_load = history[-1]['avg_gpu_util']/100.0 if history else 0.15
        mu, unc, risk = controller.predict_risk(severity, drift_slope, rolling_fail, gpu_load); novelty = controller.estimate_novelty(domain_name, unc); robust_risk = controller.robust_risk(risk, novelty)
        action = controller.select_action(robust_risk)
        if prev_action == 'A3' and prev_delta_loss > 0:
            action = ACTION_SPACE['A2']
        steps = _action_steps(action.name)
        before = evaluate_dialogue(model, tokenizer, eval_loader, device, max_gen_batches=gen_batches); clear_before = evaluate_dialogue(model, tokenizer, clear_loader, device, max_gen_batches=0)
        pre_state = {k: v.detach().clone().cpu() for k, v in lora_state_dict(model).items()}
        iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': action.name, 'adapt_iter': 0, 'robust_risk': robust_risk, 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_loss': before['eval_loss'], 'iter_after_ppl': before['eval_ppl'], 'iter_after_bleu': before['response_bleu'], 'iter_after_f1': before['response_f1'], 'iter_clear_after_loss': clear_before['eval_loss'], 'rollback': 0})
        t0 = time.time(); monitor.start(); _adapt(model, tokenizer, train_loader, source_iter, eval_loader, clear_loader, device, action.name, steps, lr, lambda_src, anchor, lambda_l2, iter_eval_every, rid, domain_name, robust_risk, iteration_history); after = evaluate_dialogue(model, tokenizer, eval_loader, device, max_gen_batches=gen_batches); clear_after = evaluate_dialogue(model, tokenizer, clear_loader, device, max_gen_batches=0)
        rollback = 0
        if clear_after['eval_loss'] > clear_before['eval_loss'] + clear_guard_max_loss_increase:
            model.load_state_dict(pre_state, strict=False); after = evaluate_dialogue(model, tokenizer, eval_loader, device, max_gen_batches=gen_batches); clear_after = evaluate_dialogue(model, tokenizer, clear_loader, device, max_gen_batches=0); rollback = 1
            iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': action.name, 'adapt_iter': -1, 'robust_risk': robust_risk, 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_loss': after['eval_loss'], 'iter_after_ppl': after['eval_ppl'], 'iter_after_bleu': after['response_bleu'], 'iter_after_f1': after['response_f1'], 'iter_clear_after_loss': clear_after['eval_loss'], 'rollback': 1})
        monitor.stop(); elapsed = time.time() - t0
        delta_loss = after['eval_loss'] - before['eval_loss']; rolling_fail = 0.7 * rolling_fail + 0.3 * max(0.0, min(1.0, clear_after['eval_loss'] / 5.0)); prev_severity = severity; prev_action = action.name; prev_delta_loss = clear_after['eval_loss'] - clear_before['eval_loss']
        row = {'round': rid, 'target_domain': domain_name, 'action': action.name, 'action_steps': steps, 'severity': severity, 'risk_mean': mu, 'uncertainty': unc, 'risk_score': risk, 'novelty': novelty, 'robust_risk': robust_risk, 'before_loss': before['eval_loss'], 'after_loss': after['eval_loss'], 'delta_loss': delta_loss, 'before_ppl': before['eval_ppl'], 'after_ppl': after['eval_ppl'], 'before_bleu': before['response_bleu'], 'after_bleu': after['response_bleu'], 'before_f1': before['response_f1'], 'after_f1': after['response_f1'], 'clear_before_loss': clear_before['eval_loss'], 'clear_after_loss': clear_after['eval_loss'], 'rollback': rollback, 'retraining_time_s': elapsed, **monitor.summarize()}
        history.append(row); write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False); write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {domain_name} action={action.name} steps={steps} loss={before["eval_loss"]:.4f}->{after["eval_loss"]:.4f} bleu={before["response_bleu"]:.4f}->{after["response_bleu"]:.4f} f1={before["response_f1"]:.4f}->{after["response_f1"]:.4f}')
    with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys())); w.writeheader(); w.writerows(history)
    with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in iteration_history for k in r.keys()})); w.writeheader(); w.writerows(iteration_history)
    summary = {'num_rounds': len(history), 'num_cycles': num_cycles, 'windows_per_domain': windows_per_domain, 'avg_before_loss': sum(h['before_loss'] for h in history)/max(len(history),1), 'avg_after_loss': sum(h['after_loss'] for h in history)/max(len(history),1), 'avg_delta_loss': sum(h['delta_loss'] for h in history)/max(len(history),1), 'avg_after_bleu': sum(h['after_bleu'] for h in history)/max(len(history),1), 'avg_after_f1': sum(h['after_f1'] for h in history)/max(len(history),1), 'total_energy_j': sum(h['energy_j'] for h in history), 'avg_gpu_mem_mb': sum(h['avg_gpu_mem_mb'] for h in history)/max(len(history),1), 'num_iteration_records': len(iteration_history), 'iter_eval_every': iter_eval_every}
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
