from __future__ import annotations

import os, sys, time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List
import torch

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed
from applications.dialogue_generation.da_baselines import *

set_random_seed(1); torch.set_num_threads(4)

def _ema_update(teacher, student, alpha):
    with torch.no_grad():
        for pt, ps in zip(teacher.parameters(), student.parameters()):
            pt.data.mul_(alpha).add_(ps.data, alpha=1.0 - alpha)

def _restore_lora(student, anchor, prob):
    if prob <= 0: return
    with torch.no_grad():
        for n, p in student.named_parameters():
            if p.requires_grad and n in anchor:
                mask = torch.rand_like(p) < prob
                if mask.any(): p.data[mask] = anchor[n].to(p.device)[mask]

def _adapt(student, teacher, tokenizer, train_loader, eval_loader, clear_loader, device, steps, lr, ema_alpha, conf_th, restore_prob, iter_eval_every, rid, domain_name, hist):
    if steps <= 0: return
    set_lora_layers_trainable(student, None)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    anchor = {n: p.detach().clone().cpu() for n, p in student.named_parameters() if p.requires_grad}
    step = 0
    while step < steps:
        for batch in train_loader:
            student.train(); teacher.eval()
            loss_t, used = pseudo_ce_loss(student, teacher, batch, device, conf_th=conf_th)
            opt.zero_grad(set_to_none=True); loss_t.backward(); opt.step()
            _ema_update(teacher, student, ema_alpha); _restore_lora(student, anchor, restore_prob)
            step += 1
            if step % max(iter_eval_every, 1) == 0 or step == steps:
                m = eval_metrics(teacher, tokenizer, eval_loader, device, int(os.environ.get('DA_ITER_GEN_BATCHES','0')))
                c = eval_metrics(teacher, tokenizer, clear_loader, device, 0)
                hist.append({'round':rid,'target_domain':domain_name,'action':'CoTTA','adapt_iter':step,'robust_risk':0.0,'loss_total':float(loss_t.detach().item()),'loss_t':float(loss_t.detach().item()),'loss_src':0.0,'loss_l2':0.0,'pseudo_token_frac':float(used),'iter_after_loss':m['eval_loss'],'iter_after_ppl':m['eval_ppl'],'iter_after_bleu':m['response_bleu'],'iter_after_f1':m['response_f1'],'iter_clear_after_loss':c['eval_loss'],'rollback':0})
            if step >= steps: break

def main():
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); gpu_idx=int(os.environ.get('DA_GPU_IDX','0'))
    tag=os.environ.get('DA_TAG','cotta-dg'); num_cycles=int(os.environ.get('DA_NUM_CYCLES','5')); windows=int(os.environ.get('DA_WINDOWS_PER_DOMAIN','2'))
    bs=int(os.environ.get('DA_BATCH_SIZE','1')); workers=int(os.environ.get('DA_NUM_WORKERS','0')); train_n=int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW','32')); eval_n=int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW','32'))
    steps=int(os.environ.get('DA_COTTA_STEPS', os.environ.get('DA_A2_STEPS','16'))); lr=float(os.environ.get('DA_LR','1e-4')); iter_every=int(os.environ.get('DA_ITER_EVAL_EVERY','5')); gen_batches=int(os.environ.get('DA_EVAL_GEN_BATCHES','2'))
    ema_alpha=float(os.environ.get('DA_COTTA_EMA_ALPHA','0.999')); conf_th=float(os.environ.get('DA_COTTA_CONF_TH','0.40')); restore_prob=float(os.environ.get('DA_COTTA_RESTORE_PROB','0.001'))
    stream_root=os.environ.get('DA_DG_STREAM_ROOT', STREAM_ROOT_DEFAULT)
    student, tokenizer = load_model_tokenizer(True); student.to(device); teacher=deepcopy(student).to(device); teacher.eval()
    monitor=NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0); log_dir=get_res_save_dir(__file__, tag=tag); Path(log_dir).mkdir(parents=True, exist_ok=True)
    history=[]; iters=[]; clear_loader=make_loader(stream_root,'hotel',int(os.environ.get('DA_CLEAR_GUARD_SAMPLES',str(max(eval_n,64)))),bs,workers,42,tokenizer,False)
    for rid, domain in enumerate(stream_domains(num_cycles, windows)):
        name=f'MultiWOZ-{domain}'; seed=1000+rid
        train_loader=make_loader(stream_root,domain,train_n,bs,workers,seed,tokenizer,True); eval_loader=make_loader(stream_root,domain,eval_n,bs,workers,seed+13,tokenizer,False)
        before=eval_metrics(teacher,tokenizer,eval_loader,device,gen_batches); clear_before=eval_metrics(teacher,tokenizer,clear_loader,device,0); iters.append(base_iter_record(rid,name,'CoTTA',before,clear_before))
        t0=time.time(); monitor.start(); _adapt(student,teacher,tokenizer,train_loader,eval_loader,clear_loader,device,steps,lr,ema_alpha,conf_th,restore_prob,iter_every,rid,name,iters); after=eval_metrics(teacher,tokenizer,eval_loader,device,gen_batches); clear_after=eval_metrics(teacher,tokenizer,clear_loader,device,0); monitor.stop(); elapsed=time.time()-t0
        row=round_row(rid,name,'CoTTA',steps,before,after,clear_before,clear_after,0,elapsed,monitor.summarize(),{'cotta_ema_alpha':ema_alpha,'cotta_conf_th':conf_th,'cotta_restore_prob':restore_prob})
        history.append(row); write_json(os.path.join(log_dir,'round_metrics.json'),history,backup=False); write_json(os.path.join(log_dir,'iteration_metrics.json'),iters,backup=False); logger.info(f'[round={rid}] {name} CoTTA bleu={before["response_bleu"]:.4f}->{after["response_bleu"]:.4f}')
    finish(log_dir, history, iters, num_cycles, windows, iter_every, {'cotta_steps':steps})
if __name__=='__main__': main()
