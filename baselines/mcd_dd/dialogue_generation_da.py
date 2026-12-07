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
def _collect_concept_vector(model, loader, device, max_batches: int):
    feats = []
    for bi, batch in enumerate(loader):
        if bi >= max_batches:
            break
        out = model(
            input_ids=batch['input_ids'].to(device),
            attention_mask=batch['attention_mask'].to(device),
            output_hidden_states=True,
        )
        hs = out.hidden_states[-1]
        mask = batch['attention_mask'].to(device).unsqueeze(-1).to(dtype=hs.dtype)
        denom = mask.sum(dim=1).clamp_min(1.0)
        pooled = (hs * mask).sum(dim=1) / denom
        feats.append(pooled.float())
    if not feats:
        return torch.zeros(1, device=device)
    x = torch.cat(feats, dim=0)
    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=False)
    return torch.cat([mean, std], dim=0).detach().cpu()


def _concept_discrepancy(a: torch.Tensor, b: torch.Tensor) -> float:
    a = F.normalize(a.float(), dim=0)
    b = F.normalize(b.float(), dim=0)
    return float(torch.norm(a - b, p=2).item())


def _steps_from_score(score: float, a1: int, a2: int, a3: int) -> int:
    if score < 0.15:
        return 0
    if score < 0.35:
        return a1
    if score < 0.65:
        return a2
    return a3


def _adapt(
    model,
    tokenizer,
    train_loader,
    source_iter,
    eval_loader,
    clear_loader,
    device,
    steps: int,
    lr: float,
    lambda_src: float,
    lambda_l2: float,
    anchor,
    iter_every: int,
    rid: int,
    name: str,
    risk: float,
    hist,
):
    if steps <= 0:
        return
    set_lora_layers_trainable(model, None)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    step = 0
    while step < steps:
        for batch in train_loader:
            loss_t = entropy_loss(model, batch, device)
            loss_src = source_replay_loss(model, source_iter, device, lambda_src)
            loss_l2 = lora_l2_loss(model, anchor, device, lambda_l2)
            loss = loss_t + float(lambda_src) * loss_src + float(lambda_l2) * loss_l2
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
                        'action': 'MCD-DD',
                        'adapt_iter': step,
                        'robust_risk': float(risk),
                        'loss_total': float(loss.detach().item()),
                        'loss_t': float(loss_t.detach().item()),
                        'loss_src': float(loss_src.detach().item()),
                        'loss_l2': float(loss_l2.detach().item()),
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
    tag = os.environ.get('DA_TAG', 'mcddd-dg')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '5'))
    windows = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '1'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '0'))
    train_n = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '32'))
    eval_n = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '32'))
    lr = float(os.environ.get('DA_LR', '1e-4'))
    iter_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '5'))
    gen_batches = int(os.environ.get('DA_EVAL_GEN_BATCHES', '1'))
    lambda_src = float(os.environ.get('DA_LAMBDA_SRC', '0.5'))
    lambda_l2 = float(os.environ.get('DA_LAMBDA_L2', '1e-4'))
    guard = float(os.environ.get('DA_CLEAR_GUARD_MAX_LOSS_INCREASE', '0.25'))
    detect_batches = int(os.environ.get('DA_MCDDD_DETECT_BATCHES', '2'))
    history_windows = int(os.environ.get('DA_MCDDD_HISTORY_WINDOWS', '3'))
    percentile = float(os.environ.get('DA_MCDDD_PERCENTILE', '0.75'))
    a1 = int(os.environ.get('DA_A1_STEPS', '8'))
    a2 = int(os.environ.get('DA_A2_STEPS', '16'))
    a3 = int(os.environ.get('DA_A3_STEPS', '32'))
    stream_root = os.environ.get('DA_DG_STREAM_ROOT', STREAM_ROOT_DEFAULT)

    model, tokenizer = load_model_tokenizer(True)
    model.to(device)
    anchor = lora_state_dict(model)

    source_iter = None
    if os.environ.get('DA_USE_SOURCE_REPLAY', '1') == '1':
        source_iter = infinite(
            make_loader(
                stream_root,
                'source_train',
                int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '128')),
                int(os.environ.get('DA_SOURCE_REPLAY_BATCH', '1')),
                workers,
                2027,
                tokenizer,
                True,
            )
        )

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

    concept_bank = deque(maxlen=max(history_windows, 1))

    for rid, domain in enumerate(stream_domains(num_cycles, windows)):
        name = f'MultiWOZ-{domain}'
        seed = 1000 + rid
        train_loader = make_loader(stream_root, domain, train_n, bs, workers, seed, tokenizer, True)
        eval_loader = make_loader(stream_root, domain, eval_n, bs, workers, seed + 13, tokenizer, False)

        before = eval_metrics(model, tokenizer, eval_loader, device, gen_batches)
        clear_before = eval_metrics(model, tokenizer, clear_loader, device, 0)
        concept = _collect_concept_vector(model, train_loader, device, detect_batches)

        if len(concept_bank) < history_windows:
            discrepancy = 0.0
            threshold = 1e9
            risk = 0.0
            steps = 0
            action = 'MCD-DD-WARMUP'
        else:
            dists = [_concept_discrepancy(concept, prev) for prev in concept_bank]
            hist_dists = []
            bank_list = list(concept_bank)
            for i in range(len(bank_list)):
                for j in range(i + 1, len(bank_list)):
                    hist_dists.append(_concept_discrepancy(bank_list[i], bank_list[j]))
            threshold = float(np.quantile(hist_dists, percentile)) if hist_dists else float(np.mean(dists))
            discrepancy = float(max(dists))
            risk = float(min(1.0, discrepancy / max(threshold, 1e-6)))
            steps = _steps_from_score(risk, a1, a2, a3)
            action = 'MCD-DD'

        iters.append(
            base_iter_record(
                rid,
                name,
                action,
                before,
                clear_before,
                {
                    'discrepancy': discrepancy,
                    'threshold': threshold,
                    'history_size': len(concept_bank),
                },
            )
        )

        pre = deepcopy(model.state_dict())
        t0 = time.time()
        monitor.start()
        _adapt(
            model,
            tokenizer,
            train_loader,
            source_iter,
            eval_loader,
            clear_loader,
            device,
            steps,
            lr,
            lambda_src,
            lambda_l2,
            anchor,
            iter_every,
            rid,
            name,
            risk,
            iters,
        )
        after = eval_metrics(model, tokenizer, eval_loader, device, gen_batches)
        clear_after = eval_metrics(model, tokenizer, clear_loader, device, 0)
        rollback = 0
        if clear_after['eval_loss'] > clear_before['eval_loss'] + guard:
            model.load_state_dict(pre)
            after = before
            clear_after = clear_before
            rollback = 1
            steps = 0
        monitor.stop()
        elapsed = time.time() - t0

        row = round_row(
            rid,
            name,
            action,
            steps,
            before,
            after,
            clear_before,
            clear_after,
            rollback,
            elapsed,
            monitor.summarize(),
            {
                'discrepancy': discrepancy,
                'threshold': threshold,
                'history_size': len(concept_bank),
            },
        )
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iters, backup=False)
        logger.info(
            f'[round={rid}] {name} {action} discrepancy={discrepancy:.4f} '
            f'steps={steps} bleu={before["response_bleu"]:.4f}->{after["response_bleu"]:.4f}'
        )

        concept_bank.append(concept)

    finish(
        log_dir,
        history,
        iters,
        num_cycles,
        windows,
        iter_every,
        {
            'mcddd_history_windows': history_windows,
            'mcddd_percentile': percentile,
        },
    )


if __name__ == '__main__':
    main()
