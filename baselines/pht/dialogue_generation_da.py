
from __future__ import annotations
import os, sys, time
from copy import deepcopy
from collections import deque
from pathlib import Path
import numpy as np
import torch
from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed
from applications.dialogue_generation.da_baselines import *
set_random_seed(1); torch.set_num_threads(4)

def _steps_from_risk(risk, base_steps):
    if risk < 0.15: return 0
    if risk < 0.35: return max(1, int(round(base_steps * 0.5)))
    if risk < 0.65: return int(base_steps)
    return int(round(base_steps * 1.5))

def _adapt_pseudo(model, tokenizer, train_loader, source_iter, eval_loader, clear_loader, device, steps, lr, lambda_src, lambda_l2, anchor, iter_every, rid, name, action, risk, hist):
    if steps <= 0: return
    set_lora_layers_trainable(model, None); params=[p for p in model.parameters() if p.requires_grad]
    if not params: return
    opt=torch.optim.AdamW(params, lr=lr); step=0
    while step < steps:
        for batch in train_loader:
            lt=entropy_loss(model,batch,device); ls=source_replay_loss(model,source_iter,device,lambda_src); ll=lora_l2_loss(model,anchor,device,lambda_l2); loss=lt+lambda_src*ls+lambda_l2*ll
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step+=1
            if step % max(iter_every,1)==0 or step==steps:
                m=eval_metrics(model,tokenizer,eval_loader,device,int(os.environ.get('DA_ITER_GEN_BATCHES','0'))); c=eval_metrics(model,tokenizer,clear_loader,device,0)
                hist.append({'round':rid,'target_domain':name,'action':action,'adapt_iter':step,'robust_risk':float(risk),'loss_total':float(loss.detach().item()),'loss_t':float(lt.detach().item()),'loss_src':float(ls.detach().item()),'loss_l2':float(ll.detach().item()),'iter_after_loss':m['eval_loss'],'iter_after_ppl':m['eval_ppl'],'iter_after_bleu':m['response_bleu'],'iter_after_f1':m['response_f1'],'iter_clear_after_loss':c['eval_loss'],'rollback':0})
            if step >= steps: break


def main():
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); gpu_idx=int(os.environ.get('DA_GPU_IDX','0'))
    tag=os.environ.get('DA_TAG','pht-dg'); num_cycles=int(os.environ.get('DA_NUM_CYCLES','5')); windows=int(os.environ.get('DA_WINDOWS_PER_DOMAIN','2'))
    bs=int(os.environ.get('DA_BATCH_SIZE','1')); workers=int(os.environ.get('DA_NUM_WORKERS','0')); train_n=int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW','32')); eval_n=int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW','32'))
    lr=float(os.environ.get('DA_LR','1e-4')); iter_every=int(os.environ.get('DA_ITER_EVAL_EVERY','5')); gen_batches=int(os.environ.get('DA_EVAL_GEN_BATCHES','2')); base_steps=int(os.environ.get('DA_PHT_STEPS',os.environ.get('DA_A2_STEPS','16')))
    delta=float(os.environ.get('DA_PHT_DELTA','0.01')); threshold=float(os.environ.get('DA_PHT_THRESHOLD','0.05')); lambda_src=float(os.environ.get('DA_LAMBDA_SRC','0.5')); lambda_l2=float(os.environ.get('DA_LAMBDA_L2','1e-4')); guard=float(os.environ.get('DA_CLEAR_GUARD_MAX_LOSS_INCREASE','0.25')); concept_batches=int(os.environ.get('DA_PHT_CONCEPT_BATCHES','2'))
    stream_root=os.environ.get('DA_DG_STREAM_ROOT', STREAM_ROOT_DEFAULT); model,tokenizer=load_model_tokenizer(True); model.to(device); anchor=lora_state_dict(model)
    source_iter=None
    if os.environ.get('DA_USE_SOURCE_REPLAY','1')=='1': source_iter=infinite(make_loader(stream_root,'source_train',int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES','128')),int(os.environ.get('DA_SOURCE_REPLAY_BATCH','1')),workers,2027,tokenizer,True))
    monitor=NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0); log_dir=get_res_save_dir(__file__, tag=tag); Path(log_dir).mkdir(parents=True, exist_ok=True); history=[]; iters=[]; clear_loader=make_loader(stream_root,'hotel',int(os.environ.get('DA_CLEAR_GUARD_SAMPLES',str(max(eval_n,64)))),bs,workers,42,tokenizer,False)
    mean=0.0; min_cum=0.0; cum=0.0; n=0
    for rid,domain in enumerate(stream_domains(num_cycles,windows)):
        name=f'MultiWOZ-{domain}'; seed=1000+rid; train_loader=make_loader(stream_root,domain,train_n,bs,workers,seed,tokenizer,True); eval_loader=make_loader(stream_root,domain,eval_n,bs,workers,seed+13,tokenizer,False)
        before=eval_metrics(model,tokenizer,eval_loader,device,gen_batches); clear_before=eval_metrics(model,tokenizer,clear_loader,device,0); cur=collect_window_stats(model,train_loader,device,concept_batches); signal=cur['entropy'] + 0.25*cur['proxy_loss']; n+=1; mean += (signal-mean)/n; cum += signal - mean - delta; min_cum=min(min_cum,cum); ph_stat=cum-min_cum; trigger=ph_stat>threshold; risk=float(min(1.0,max(0.0,ph_stat/max(threshold,1e-6))))
        steps=base_steps if trigger else 0; iters.append(base_iter_record(rid,name,'PHT-M-base',before,clear_before,{'pht_stat':ph_stat,'pht_trigger':int(trigger),'proxy_entropy':cur['entropy']}))
        pre=deepcopy(model.state_dict()); t0=time.time(); monitor.start(); _adapt_pseudo(model,tokenizer,train_loader,source_iter,eval_loader,clear_loader,device,steps,lr,lambda_src,lambda_l2,anchor,iter_every,rid,name,'PHT-M',risk,iters); after=eval_metrics(model,tokenizer,eval_loader,device,gen_batches); clear_after=eval_metrics(model,tokenizer,clear_loader,device,0); rollback=0
        if clear_after['eval_loss'] > clear_before['eval_loss'] + guard: model.load_state_dict(pre); after=before; clear_after=clear_before; rollback=1; steps=0
        if trigger: cum=0.0; min_cum=0.0
        monitor.stop(); elapsed=time.time()-t0; row=round_row(rid,name,'PHT-M',steps,before,after,clear_before,clear_after,rollback,elapsed,monitor.summarize(),{'pht_stat':ph_stat,'pht_trigger':int(trigger),'proxy_entropy':cur['entropy']})
        history.append(row); write_json(os.path.join(log_dir,'round_metrics.json'),history,backup=False); write_json(os.path.join(log_dir,'iteration_metrics.json'),iters,backup=False); logger.info(f'[round={rid}] {name} PHT stat={ph_stat:.3f} steps={steps} bleu={before["response_bleu"]:.4f}->{after["response_bleu"]:.4f}')
    finish(log_dir,history,iters,num_cycles,windows,iter_every,{'pht_steps':base_steps,'pht_threshold':threshold})
if __name__=='__main__': main()
