from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.dl.common.env import set_random_seed

from applications.dialogue_generation.multiwoz import (
    BASE_MODEL_DEFAULT,
    SOURCE_LORA_DEFAULT,
    STREAM_ROOT_DEFAULT,
    DialogueDataset,
    collate_dialogue,
    inject_lora,
    load_jsonl,
    sample_subset,
    save_lora_checkpoint,
    set_lora_trainable,
)

set_random_seed(1)
torch.set_num_threads(4)


def main():
    base_model = os.environ.get('DA_BASE_MODEL', BASE_MODEL_DEFAULT)
    stream_root = os.environ.get('DA_DG_STREAM_ROOT', STREAM_ROOT_DEFAULT)
    out_ckpt = os.environ.get('DA_SOURCE_LORA_OUT', SOURCE_LORA_DEFAULT)
    samples = int(os.environ.get('DA_SOURCE_SAMPLES', '2048'))
    epochs = int(os.environ.get('DA_SOURCE_EPOCHS', '1'))
    bs = int(os.environ.get('DA_SOURCE_BATCH_SIZE', '1'))
    workers = int(os.environ.get('DA_SOURCE_NUM_WORKERS', '0'))
    lr = float(os.environ.get('DA_SOURCE_LR', '2e-4'))
    max_len = int(os.environ.get('DA_MAX_SEQ_LEN', '512'))
    rank = int(os.environ.get('DA_LORA_RANK', '8'))
    alpha = float(os.environ.get('DA_LORA_ALPHA', '16'))
    dropout = float(os.environ.get('DA_LORA_DROPOUT', '0.05'))
    target_modules = [x.strip() for x in os.environ.get('DA_LORA_TARGETS', 'q_proj,v_proj').split(',') if x.strip()]
    grad_accum = int(os.environ.get('DA_GRAD_ACCUM_STEPS', '1'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_model, local_files_only=True, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    injected = inject_lora(model, target_modules, rank, alpha, dropout)
    set_lora_trainable(model)
    model.to(device)
    model.train()

    rows = load_jsonl(os.path.join(stream_root, 'source_train.jsonl'))
    rows = [row for row in rows if row.get('split', 'train') == 'train']
    if not rows:
        raise ValueError('source_train.jsonl contains no training examples')
    ds = DialogueDataset(rows, tokenizer, max_length=max_len)
    ds = sample_subset(ds, samples, seed=1)
    loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=workers, collate_fn=lambda b: collate_dialogue(b, tokenizer.pad_token_id))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    global_step = 0
    opt.zero_grad(set_to_none=True)
    for epoch in range(epochs):
        for step, batch in enumerate(loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            group_size = max(grad_accum, 1)
            group_start = (step // group_size) * group_size
            loss = out.loss / min(group_size, len(loader) - group_start)
            loss.backward()
            if (step + 1) % group_size == 0 or step + 1 == len(loader):
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 20 == 0:
                    print(f'[source] epoch={epoch} step={global_step} loss={float(loss.detach().item() * max(grad_accum, 1)):.4f}')
    meta = {
        'base_model': base_model,
        'out_ckpt': out_ckpt,
        'samples': samples,
        'epochs': epochs,
        'batch_size': bs,
        'lr': lr,
        'global_step': global_step,
        'lora_rank': rank,
        'lora_alpha': alpha,
        'lora_dropout': dropout,
        'lora_targets': target_modules,
        'num_lora_modules': injected,
    }
    save_lora_checkpoint(out_ckpt, model, meta)
    Path(out_ckpt + '.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
