from __future__ import annotations

import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.dialogue_generation.da_baselines import *

set_random_seed(1)
torch.set_num_threads(4)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=x.dtype).unsqueeze(-1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (x * mask).sum(dim=1) / denom


def _rbf_kernel(x: torch.Tensor, y: torch.Tensor, gamma: float) -> torch.Tensor:
    x2 = (x * x).sum(dim=1, keepdim=True)
    y2 = (y * y).sum(dim=1, keepdim=True).t()
    dist2 = (x2 + y2 - 2.0 * x @ y.t()).clamp_min(0.0)
    return torch.exp(-float(gamma) * dist2)


def _mmd2_rbf(x: torch.Tensor, y: torch.Tensor, gamma: float) -> torch.Tensor:
    return _rbf_kernel(x, x, gamma).mean() + _rbf_kernel(y, y, gamma).mean() - 2.0 * _rbf_kernel(x, y, gamma).mean()


def _extract_features(model, batch, device):
    out = model(
        input_ids=batch['input_ids'].to(device),
        attention_mask=batch['attention_mask'].to(device),
        output_hidden_states=True,
    )
    feat = _masked_mean(out.hidden_states[-1], batch['attention_mask'].to(device))
    return F.normalize(feat.float(), dim=1), out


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
    lambda_mmd: float,
    lambda_ent: float,
    gamma: float,
    iter_every: int,
    rid: int,
    name: str,
    hist,
):
    if steps <= 0 or source_iter is None:
        return
    set_lora_layers_trainable(model, None)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    opt = torch.optim.AdamW(params, lr=lr)
    step = 0
    while step < steps:
        for tgt in train_loader:
            src = next(source_iter)
            model.train()

            feat_t, out_t = _extract_features(model, tgt, device)
            feat_s, out_s = _extract_features(model, src, device)

            loss_src = supervised_loss(model, src, device)
            loss_mmd = _mmd2_rbf(feat_s, feat_t, gamma)
            loss_ent = entropy_from_logits(out_t.logits).mean()
            loss = loss_src + float(lambda_mmd) * loss_mmd + float(lambda_ent) * loss_ent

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
                        'action': 'MMD-UDA',
                        'adapt_iter': step,
                        'robust_risk': 0.0,
                        'loss_total': float(loss.detach().item()),
                        'loss_t': float(loss_mmd.detach().item()),
                        'loss_src': float(loss_src.detach().item()),
                        'loss_l2': 0.0,
                        'loss_ent': float(loss_ent.detach().item()),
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
    tag = os.environ.get('DA_TAG', 'mmd-uda-dg')
    num_cycles = int(os.environ.get('DA_NUM_CYCLES', '5'))
    windows = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '1'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '0'))
    train_n = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '32'))
    eval_n = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '32'))
    steps = int(os.environ.get('DA_MMD_STEPS', os.environ.get('DA_A2_STEPS', '16')))
    lr = float(os.environ.get('DA_LR', '1e-4'))
    lambda_mmd = float(os.environ.get('DA_MMD_LAMBDA', '0.5'))
    lambda_ent = float(os.environ.get('DA_MMD_ENT_LAMBDA', '0.1'))
    gamma = float(os.environ.get('DA_MMD_GAMMA', '1.0'))
    iter_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '5'))
    gen_batches = int(os.environ.get('DA_EVAL_GEN_BATCHES', '1'))
    guard = float(os.environ.get('DA_CLEAR_GUARD_MAX_LOSS_INCREASE', '0.25'))
    stream_root = os.environ.get('DA_DG_STREAM_ROOT', STREAM_ROOT_DEFAULT)

    model, tokenizer = load_model_tokenizer(True)
    model.to(device)
    source_loader = make_loader(
        stream_root,
        'source_train',
        int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '128')),
        int(os.environ.get('DA_SOURCE_REPLAY_BATCH', '1')),
        workers,
        2027,
        tokenizer,
        True,
    )
    source_iter = infinite(source_loader)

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

    for rid, domain in enumerate(stream_domains(num_cycles, windows)):
        name = f'MultiWOZ-{domain}'
        seed = 1000 + rid
        train_loader = make_loader(stream_root, domain, train_n, bs, workers, seed, tokenizer, True)
        eval_loader = make_loader(stream_root, domain, eval_n, bs, workers, seed + 13, tokenizer, False)

        before = eval_metrics(model, tokenizer, eval_loader, device, gen_batches)
        clear_before = eval_metrics(model, tokenizer, clear_loader, device, 0)
        iters.append(base_iter_record(rid, name, 'MMD-UDA', before, clear_before))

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
            lambda_mmd,
            lambda_ent,
            gamma,
            iter_every,
            rid,
            name,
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
            steps_used = 0
        else:
            steps_used = steps
        monitor.stop()
        elapsed = time.time() - t0

        row = round_row(
            rid,
            name,
            'MMD-UDA',
            steps_used,
            before,
            after,
            clear_before,
            clear_after,
            rollback,
            elapsed,
            monitor.summarize(),
            {
                'mmd_lambda': lambda_mmd,
                'mmd_ent_lambda': lambda_ent,
                'mmd_gamma': gamma,
            },
        )
        history.append(row)
        write_json(os.path.join(log_dir, 'round_metrics.json'), history, backup=False)
        write_json(os.path.join(log_dir, 'iteration_metrics.json'), iters, backup=False)
        logger.info(
            f'[round={rid}] {name} MMD-UDA steps={steps_used} '
            f'bleu={before["response_bleu"]:.4f}->{after["response_bleu"]:.4f}'
        )

    finish(
        log_dir,
        history,
        iters,
        num_cycles,
        windows,
        iter_every,
        {
            'mmd_steps': steps,
            'mmd_lambda': lambda_mmd,
            'mmd_ent_lambda': lambda_ent,
        },
    )


if __name__ == '__main__':
    main()
