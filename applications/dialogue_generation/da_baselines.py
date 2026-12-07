from __future__ import annotations

import csv
import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger

from applications.dialogue_generation.multiwoz import (
    BASE_MODEL_DEFAULT,
    DOMAINS,
    SOURCE_LORA_DEFAULT,
    STREAM_ROOT_DEFAULT,
    DialogueDataset,
    collate_dialogue,
    evaluate_dialogue,
    inject_lora,
    load_jsonl,
    load_lora_state,
    lora_state_dict,
    sample_subset,
    set_lora_trainable,
)
from applications.dialogue_generation.resource_monitor import NvidiaResourceMonitor


def load_model_tokenizer(train_lora: bool = True):
    base_model = os.environ.get('DA_BASE_MODEL', BASE_MODEL_DEFAULT)
    source_lora = os.environ.get('DA_SOURCE_LORA_CKPT', SOURCE_LORA_DEFAULT)
    rank = int(os.environ.get('DA_LORA_RANK', '8'))
    alpha = float(os.environ.get('DA_LORA_ALPHA', '16'))
    dropout = float(os.environ.get('DA_LORA_DROPOUT', '0.05'))
    targets = [x.strip() for x in os.environ.get('DA_LORA_TARGETS', 'q_proj,v_proj').split(',') if x.strip()]
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base_model, local_files_only=True, torch_dtype=dtype)
    inject_lora(model, targets, rank, alpha, dropout)
    load_lora_state(model, source_lora, strict=True)
    if train_lora:
        set_lora_trainable(model)
    else:
        for p in model.parameters():
            p.requires_grad = False
    return model, tokenizer


def make_loader(stream_root, domain, n, bs, workers, seed, tokenizer, shuffle):
    rows = load_jsonl(os.path.join(stream_root, f'{domain}.jsonl'))
    ds = DialogueDataset(rows, tokenizer, max_length=int(os.environ.get('DA_MAX_SEQ_LEN', '512')))
    if n > 0:
        ds = sample_subset(ds, n, seed)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, collate_fn=lambda b: collate_dialogue(b, tokenizer.pad_token_id))


def stream_domains(num_cycles: int, windows_per_domain: int) -> List[str]:
    return [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]


def infinite(loader):
    while True:
        for b in loader:
            yield b


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    return -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)


def supervised_loss(model, batch, device):
    out = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device), labels=batch['labels'].to(device))
    return out.loss


def entropy_loss(model, batch, device):
    out = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device))
    mask = batch['labels'].to(device).ne(-100)
    ent = entropy_from_logits(out.logits)
    if mask.any():
        return ent[mask].mean()
    return ent.mean()


def pseudo_ce_loss(student, teacher, batch, device, conf_th: float = 0.0):
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    labels_mask = batch['labels'].to(device).ne(-100)
    with torch.no_grad():
        t_logits = teacher(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = torch.softmax(t_logits, dim=-1)
        conf, pseudo = probs.max(dim=-1)
        mask = labels_mask & (conf >= float(conf_th))
    s_logits = student(input_ids=input_ids, attention_mask=attention_mask).logits
    if not mask.any():
        return torch.zeros((), device=device, requires_grad=True), 0.0
    loss = F.cross_entropy(s_logits[mask].float(), pseudo[mask])
    return loss, float(mask.float().mean().detach().item())


def source_replay_loss(model, source_iter, device, lambda_src: float):
    if source_iter is None or lambda_src <= 0:
        return torch.zeros((), device=device)
    return supervised_loss(model, next(source_iter), device)


def lora_l2_loss(model, anchor: Dict[str, torch.Tensor], device, lambda_l2: float):
    loss = torch.zeros((), device=device)
    if lambda_l2 <= 0:
        return loss
    for n, p in model.named_parameters():
        if p.requires_grad and n in anchor:
            loss = loss + (p - anchor[n].to(device)).pow(2).mean()
    return loss


def set_lora_layers_trainable(model, selected_layers: Sequence[int] | None = None):
    selected = None if selected_layers is None else {int(x) for x in selected_layers}
    for name, p in model.named_parameters():
        is_lora = '.lora_A' in name or '.lora_B' in name
        if not is_lora:
            p.requires_grad = False
            continue
        if selected is None:
            p.requires_grad = True
        else:
            p.requires_grad = any(f'model.layers.{idx}.' in name for idx in selected)


def layer_count(model) -> int:
    layers = getattr(getattr(model, 'model', None), 'layers', None)
    return len(layers) if layers is not None else 0


def collect_window_stats(model, loader, device, max_batches: int = 2) -> Dict[str, float]:
    model.eval()
    losses, ents, confs = [], [], []
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            losses.append(float(out.loss.detach().item()))
            logits = out.logits
            probs = torch.softmax(logits, dim=-1)
            conf = probs.max(dim=-1).values
            ent = entropy_from_logits(logits) / np.log(max(logits.shape[-1], 2))
            mask = labels.ne(-100)
            if mask.any():
                ents.append(float(ent[mask].mean().detach().item()))
                confs.append(float(conf[mask].mean().detach().item()))
    return {
        'proxy_loss': float(np.mean(losses)) if losses else 0.0,
        'entropy': float(np.mean(ents)) if ents else 0.0,
        'confidence': float(np.mean(confs)) if confs else 0.0,
    }


def eval_metrics(model, tokenizer, loader, device, gen_batches: int):
    return evaluate_dialogue(model, tokenizer, loader, device, max_gen_batches=gen_batches)


def base_iter_record(rid, domain_name, action, metrics, clear_metrics, extra=None):
    row = {
        'round': int(rid), 'target_domain': domain_name, 'action': action, 'adapt_iter': 0,
        'robust_risk': 0.0, 'loss_total': 0.0, 'loss_t': 0.0, 'loss_src': 0.0, 'loss_l2': 0.0,
        'iter_after_loss': metrics['eval_loss'], 'iter_after_ppl': metrics['eval_ppl'],
        'iter_after_bleu': metrics['response_bleu'], 'iter_after_f1': metrics['response_f1'],
        'iter_clear_after_loss': clear_metrics['eval_loss'], 'rollback': 0,
    }
    if extra:
        row.update(extra)
    return row


def round_row(rid, domain_name, action, steps, before, after, clear_before, clear_after, rollback, elapsed, monitor_summary, extra=None):
    row = {
        'round': int(rid), 'target_domain': domain_name, 'action': action, 'action_steps': int(steps),
        'severity': 0.0, 'risk_mean': 0.0, 'uncertainty': 0.0, 'risk_score': 0.0, 'novelty': 0.0, 'robust_risk': 0.0,
        'before_loss': before['eval_loss'], 'after_loss': after['eval_loss'], 'delta_loss': after['eval_loss'] - before['eval_loss'],
        'before_ppl': before['eval_ppl'], 'after_ppl': after['eval_ppl'],
        'before_bleu': before['response_bleu'], 'after_bleu': after['response_bleu'],
        'before_f1': before['response_f1'], 'after_f1': after['response_f1'],
        'clear_before_loss': clear_before['eval_loss'], 'clear_after_loss': clear_after['eval_loss'],
        'rollback': int(rollback), 'retraining_time_s': float(elapsed), **monitor_summary,
    }
    if extra:
        row.update(extra)
    return row


def finish(log_dir: str, history: List[Dict], iteration_history: List[Dict], num_cycles: int, windows_per_domain: int, iter_eval_every: int, extra_summary=None):
    if history:
        with open(os.path.join(log_dir, 'round_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in history for k in r.keys()})); w.writeheader(); w.writerows(history)
    if iteration_history:
        with open(os.path.join(log_dir, 'iteration_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in iteration_history for k in r.keys()})); w.writeheader(); w.writerows(iteration_history)
    summary = {
        'num_rounds': len(history), 'num_cycles': num_cycles, 'windows_per_domain': windows_per_domain,
        'avg_before_loss': float(sum(h['before_loss'] for h in history) / max(len(history), 1)) if history else 0.0,
        'avg_after_loss': float(sum(h['after_loss'] for h in history) / max(len(history), 1)) if history else 0.0,
        'avg_delta_loss': float(sum(h['delta_loss'] for h in history) / max(len(history), 1)) if history else 0.0,
        'avg_after_bleu': float(sum(h['after_bleu'] for h in history) / max(len(history), 1)) if history else 0.0,
        'avg_after_f1': float(sum(h['after_f1'] for h in history) / max(len(history), 1)) if history else 0.0,
        'total_energy_j': float(sum(h.get('energy_j', 0.0) for h in history)),
        'avg_gpu_mem_mb': float(sum(h.get('avg_gpu_mem_mb', 0.0) for h in history) / max(len(history), 1)) if history else 0.0,
        'num_iteration_records': len(iteration_history), 'iter_eval_every': int(iter_eval_every),
    }
    if extra_summary:
        summary.update(extra_summary)
    Path(os.path.join(log_dir, 'summary.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
