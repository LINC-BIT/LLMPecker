from __future__ import annotations

import os
import time
from collections import deque
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.dialogue_generation.da_baselines import *

set_random_seed(1)
torch.set_num_threads(4)


@torch.no_grad()
def _extract_env_embedding(model, loader, device, layer_idx: int, max_batches: int):
    feats = []
    for bi, batch in enumerate(loader):
        if bi >= max_batches:
            break
        out = model(
            input_ids=batch['input_ids'].to(device),
            attention_mask=batch['attention_mask'].to(device),
            output_hidden_states=True,
        )
        hs = out.hidden_states[min(max(layer_idx, 0), len(out.hidden_states) - 1)]
        mask = batch['attention_mask'].to(device).unsqueeze(-1).to(dtype=hs.dtype)
        denom = mask.sum(dim=1).clamp_min(1.0)
        pooled = (hs * mask).sum(dim=1) / denom
        feats.append(pooled.float())
    if not feats:
        return torch.zeros(1, device=device)
    x = torch.cat(feats, dim=0)
    mean = x.mean(dim=0)
    var = x.var(dim=0, unbiased=False)
    emb = torch.cat([mean, var], dim=0)
    return F.normalize(emb, dim=0)


def _cosine_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    a = F.normalize(a.float(), dim=0)
    b = F.normalize(b.float(), dim=0)
    return float((1.0 - torch.dot(a, b).item()) * 0.5)


def _nearest_state(bank, env_emb: torch.Tensor):
    best_idx = 0
    best_dist = 1e9
    for idx, item in enumerate(bank):
        dist = _cosine_distance(env_emb, item['env_emb'])
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    return bank[best_idx], float(best_dist)


def _adapt(
    model,
    tokenizer,
    train_loader,
    eval_loader,
    clear_loader,
    device,
    steps: int,
    lr: float,
    selected_layers,
    iter_every: int,
    rid: int,
    name: str,
    hist,
):
    if steps <= 0:
        return
    set_lora_layers_trainable(model, selected_layers)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    step = 0
    while step < steps:
        for batch in train_loader:
            loss = entropy_loss(model, batch, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % max(iter_every, 1) == 0 or step == steps:
                m = eval_metrics(model, tokenizer, eval_loader, device, int(os.environ.get('DA_ITER_GEN_BATCHES', '0')))
                c = eval_metrics(model, tokenizer, clear_loader, device, 0)
                hist.append(
                    {
                        'round': rid,
                        'target_domain': name,
                        'action': 'AdaShift',
                        'adapt_iter': step,
                        'robust_risk': 0.0,
                        'loss_total': float(loss.detach().item()),
                        'loss_t': float(loss.detach().item()),
                        'loss_src': 0.0,
                        'loss_l2': 0.0,
                        'iter_after_loss': m['eval_loss'],
                        'iter_after_ppl': m['eval_ppl'],
                        'iter_after_bleu': m['response_bleu'],
                        'iter_after_f1': m['response_f1'],
                        'iter_clear_after_loss': c['eval_loss'],
                        'rollback': 0,
                    }
                )
            if step >= steps:
                break


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    tag = os.environ.get('DA_TAG', 'adashift-dg')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '5'))
    windows = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '1'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '0'))
    train_n = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '32'))
    eval_n = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '32'))
    steps = int(os.environ.get('DA_ADASHIFT_STEPS', os.environ.get('DA_A2_STEPS', '16')))
    lr = float(os.environ.get('DA_ADASHIFT_ADAPTER_LR', os.environ.get('DA_LR', '1e-4')))
    iter_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '5'))
    gen_batches = int(os.environ.get('DA_EVAL_GEN_BATCHES', '1'))
    guard = float(os.environ.get('DA_CLEAR_GUARD_MAX_LOSS_INCREASE', '0.25'))
    trigger_window = int(os.environ.get('DA_ADASHIFT_TRIGGER_WINDOW', '2'))
    trigger_th = float(os.environ.get('DA_ADASHIFT_TRIGGER_TH', '0.08'))
    max_states = int(os.environ.get('DA_ADASHIFT_MAX_STATES', '4'))
    env_layer = int(os.environ.get('DA_ADASHIFT_ENV_LAYER', '1'))
    env_batches = int(os.environ.get('DA_ADASHIFT_ENV_BATCHES', '2'))
    last_n = int(os.environ.get('DA_ADASHIFT_LAST_N', '8'))
    stream_root = os.environ.get('DA_DG_STREAM_ROOT', STREAM_ROOT_DEFAULT)

    model, tokenizer = load_model_tokenizer(True)
    model.to(device)
    total_layers = layer_count(model)
    selected_layers = list(range(max(0, total_layers - last_n), total_layers))

    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0)
    log_dir = get_res_save_dir(__file__, tag=tag)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    history = []
    iters = []
    clear_loader = make_loader(
        stream_root,
        'hotel',
        int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', str(max(eval_n, 64)))),
        bs,
        workers,
        42,
        tokenizer,
        False,
    )

    recent_envs = deque(maxlen=max(trigger_window, 1))
    bank = []

    init_env = _extract_env_embedding(
        model,
        make_loader(stream_root, 'source_train', min(train_n, 64), bs, workers, 7, tokenizer, False),
        device,
        env_layer,
        env_batches,
    ).detach().cpu()
    bank.append({'state': lora_state_dict(model), 'env_emb': init_env})

    for rid, domain in enumerate(stream_domains(num_cycles, windows)):
        name = f'MultiWOZ-{domain}'
        seed = 1000 + rid
        train_loader = make_loader(stream_root, domain, train_n, bs, workers, seed, tokenizer, True)
        eval_loader = make_loader(stream_root, domain, eval_n, bs, workers, seed + 13, tokenizer, False)

        before = eval_metrics(model, tokenizer, eval_loader, device, gen_batches)
        clear_before = eval_metrics(model, tokenizer, clear_loader, device, 0)
        env_emb = _extract_env_embedding(model, train_loader, device, env_layer, env_batches).detach().cpu()

        if len(recent_envs) < trigger_window:
            drift_score = 0.0
            trigger = False
        else:
            ref = torch.stack(list(recent_envs), dim=0).mean(dim=0)
            drift_score = _cosine_distance(env_emb, ref)
            trigger = drift_score > trigger_th

        selected_state, restore_dist = _nearest_state(bank, env_emb)
        iters.append(
            base_iter_record(
                rid,
                name,
                'AdaShift' if trigger else 'AdaShift-NoUpdate',
                before,
                clear_before,
                {
                    'drift_score': drift_score,
                    'trigger': int(trigger),
                    'restore_dist': restore_dist,
                    'selected_blocks': ','.join(str(x) for x in selected_layers),
                },
            )
        )

        pre = deepcopy(model.state_dict())
        steps_used = 0
        t0 = time.time()
        monitor.start()
        if trigger:
            model.load_state_dict(selected_state['state'], strict=False)
            _adapt(
                model,
                tokenizer,
                train_loader,
                eval_loader,
                clear_loader,
                device,
                steps,
                lr,
                selected_layers,
                iter_every,
                rid,
                name,
                iters,
            )
            steps_used = steps
        after = eval_metrics(model, tokenizer, eval_loader, device, gen_batches)
        clear_after = eval_metrics(model, tokenizer, clear_loader, device, 0)
        rollback = 0
        if clear_after['eval_loss'] > clear_before['eval_loss'] + guard:
            model.load_state_dict(pre)
            after = before
            clear_after = clear_before
            rollback = 1
            steps_used = 0
        monitor.stop()
        elapsed = time.time() - t0

        if trigger and not rollback:
            bank.append({'state': lora_state_dict(model), 'env_emb': env_emb})
            while len(bank) > max_states:
                bank.pop(0)
        recent_envs.append(env_emb)

        row = round_row(
            rid,
            name,
            'AdaShift' if trigger else 'AdaShift-NoUpdate',
            steps_used,
            before,
            after,
            clear_before,
            clear_after,
            rollback,
            elapsed,
            monitor.summarize(),
            {
                'drift_score': drift_score,
                'trigger': int(trigger),
                'restore_dist': restore_dist,
                'state_bank_size': len(bank),
                'selected_blocks': ','.join(str(x) for x in selected_layers),
            },
        )
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iters, backup=False)
        logger.info(
            f'[round={rid}] {name} AdaShift trigger={int(trigger)} '
            f'drift={drift_score:.4f} bleu={before["response_bleu"]:.4f}->{after["response_bleu"]:.4f}'
        )

    finish(
        log_dir,
        history,
        iters,
        num_cycles,
        windows,
        iter_every,
        {
            'adashift_steps': steps,
            'adashift_trigger_window': trigger_window,
            'adashift_trigger_th': trigger_th,
        },
    )


if __name__ == '__main__':
    main()
