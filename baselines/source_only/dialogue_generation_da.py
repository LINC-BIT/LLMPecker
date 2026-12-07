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

from applications.dialogue_generation.multiwoz import BASE_MODEL_DEFAULT, DOMAINS, SOURCE_LORA_DEFAULT, STREAM_ROOT_DEFAULT, DialogueDataset, collate_dialogue, evaluate_dialogue, inject_lora, load_jsonl, load_lora_state, sample_subset, set_lora_trainable
from applications.dialogue_generation.resource_monitor import NvidiaResourceMonitor

set_random_seed(1)
torch.set_num_threads(4)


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


def _loader(stream_root, domain, n, bs, workers, seed, tokenizer):
    rows = load_jsonl(os.path.join(stream_root, f'{domain}.jsonl'))
    ds = DialogueDataset(rows, tokenizer, max_length=int(os.environ.get('DA_MAX_SEQ_LEN', '512')))
    if n > 0:
        ds = sample_subset(ds, n, seed)
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, collate_fn=lambda b: collate_dialogue(b, tokenizer.pad_token_id))


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    tag = os.environ.get('DA_TAG', 'source-only-dg')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '5'))
    windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '1'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '0'))
    eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '32'))
    gen_batches = int(os.environ.get('DA_EVAL_GEN_BATCHES', '-1'))
    stream_root = os.environ.get('DA_DG_STREAM_ROOT', STREAM_ROOT_DEFAULT)
    model, tokenizer = _load_model_tokenizer()
    model.to(device)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    iteration_history: List[Dict] = []
    clear_loader = _loader(stream_root, 'hotel', int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', str(max(eval_samples, 64)))), bs, workers, 42, tokenizer)
    stream_domains = [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]
    for rid, domain in enumerate(stream_domains):
        domain_name = f'MultiWOZ-{domain}'
        eval_loader = _loader(stream_root, domain, eval_samples, bs, workers, 1000 + rid, tokenizer)
        t0 = time.time(); monitor.start()
        metrics = evaluate_dialogue(model, tokenizer, eval_loader, device, max_gen_batches=gen_batches)
        clear = evaluate_dialogue(model, tokenizer, clear_loader, device, max_gen_batches=0)
        monitor.stop(); elapsed = time.time() - t0
        row = {'round': rid, 'target_domain': domain_name, 'action': 'Source-Only', 'action_steps': 0, 'severity': 0.0, 'risk_mean': 0.0, 'uncertainty': 0.0, 'risk_score': 0.0, 'novelty': 0.0, 'robust_risk': 0.0, 'before_loss': metrics['eval_loss'], 'after_loss': metrics['eval_loss'], 'delta_loss': 0.0, 'before_ppl': metrics['eval_ppl'], 'after_ppl': metrics['eval_ppl'], 'before_bleu': metrics['response_bleu'], 'after_bleu': metrics['response_bleu'], 'before_f1': metrics['response_f1'], 'after_f1': metrics['response_f1'], 'clear_before_loss': clear['eval_loss'], 'clear_after_loss': clear['eval_loss'], 'rollback': 0, 'retraining_time_s': elapsed, **monitor.summarize()}
        history.append(row)
        iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': 'Source-Only', 'adapt_iter': 0, 'robust_risk': 0.0, 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0, 'iter_after_loss': metrics['eval_loss'], 'iter_after_ppl': metrics['eval_ppl'], 'iter_after_bleu': metrics['response_bleu'], 'iter_after_f1': metrics['response_f1'], 'iter_clear_after_loss': clear['eval_loss'], 'rollback': 0})
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False); write_json(os.path.join(log_dir, 'iteration_metrics.json'), iteration_history, backup=False)
        logger.info(f'[round={rid}] {domain_name} source-only loss={metrics["eval_loss"]:.4f} bleu={metrics["response_bleu"]:.4f} f1={metrics["response_f1"]:.4f}')
    with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys())); w.writeheader(); w.writerows(history)
    with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(iteration_history[0].keys())); w.writeheader(); w.writerows(iteration_history)
    summary = {'num_rounds': len(history), 'num_cycles': num_cycles, 'windows_per_domain': windows_per_domain, 'avg_after_loss': sum(h['after_loss'] for h in history)/max(len(history),1), 'avg_after_bleu': sum(h['after_bleu'] for h in history)/max(len(history),1), 'avg_after_f1': sum(h['after_f1'] for h in history)/max(len(history),1), 'total_energy_j': sum(h['energy_j'] for h in history), 'avg_gpu_mem_mb': sum(h['avg_gpu_mem_mb'] for h in history)/max(len(history),1), 'num_iteration_records': len(iteration_history), 'iter_eval_every': 0}
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
