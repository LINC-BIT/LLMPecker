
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


def _weighted_source_loader(stream_root, tokenizer, workers, bs, n, pred_strength, seed):
    # Text-domain DDG-DA approximation: source replay is reweighted by deterministic sampling; stronger drift uses more replay samples.
    return make_loader(stream_root,'source_train',max(1,int(n*(1.0+pred_strength))),bs,workers,seed,tokenizer,True)

def main():
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); gpu_idx=int(os.environ.get('DA_GPU_IDX','0'))
    tag=os.environ.get('DA_TAG','ddg-da-dg'); num_cycles=int(os.environ.get('DA_NUM_CYCLES','5')); windows=int(os.environ.get('DA_WINDOWS_PER_DOMAIN','2'))
    bs=int(os.environ.get('DA_BATCH_SIZE','1')); workers=int(os.environ.get('DA_NUM_WORKERS','0')); train_n=int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW','32')); eval_n=int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW','32'))
    lr=float(os.environ.get('DA_LR','1e-4')); iter_every=int(os.environ.get('DA_ITER_EVAL_EVERY','5')); gen_batches=int(os.environ.get('DA_EVAL_GEN_BATCHES','2')); steps=int(os.environ.get('DA_DDG_STEPS',os.environ.get('DA_A2_STEPS','16')))
    lambda_l2=float(os.environ.get('DA_LAMBDA_L2','1e-4')); guard=float(os.environ.get('DA_CLEAR_GUARD_MAX_LOSS_INCREASE','0.25')); concept_batches=int(os.environ.get('DA_DDG_CONCEPT_BATCHES','2')); hist_win=int(os.environ.get('DA_DDG_HISTORY_WINDOWS','3')); replay_n=int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES','128')); replay_bs=int(os.environ.get('DA_SOURCE_REPLAY_BATCH','1'))
    stream_root=os.environ.get('DA_DG_STREAM_ROOT', STREAM_ROOT_DEFAULT); model,tokenizer=load_model_tokenizer(True); model.to(device); anchor=lora_state_dict(model); monitor=NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0); log_dir=get_res_save_dir(__file__, tag=tag); Path(log_dir).mkdir(parents=True, exist_ok=True); history=[]; iters=[]; clear_loader=make_loader(stream_root,'hotel',int(os.environ.get('DA_CLEAR_GUARD_SAMPLES',str(max(eval_n,64)))),bs,workers,42,tokenizer,False); concepts=deque(maxlen=hist_win)
    for rid,domain in enumerate(stream_domains(num_cycles,windows)):
        name=f'MultiWOZ-{domain}'; seed=1000+rid; train_loader=make_loader(stream_root,domain,train_n,bs,workers,seed,tokenizer,True); eval_loader=make_loader(stream_root,domain,eval_n,bs,workers,seed+13,tokenizer,False)
        before=eval_metrics(model,tokenizer,eval_loader,device,gen_batches); clear_before=eval_metrics(model,tokenizer,clear_loader,device,0); cur=collect_window_stats(model,train_loader,device,concept_batches)
        if concepts:
            avg_ent=float(np.mean([c['entropy'] for c in concepts])); pred_strength=float(min(1.0,max(0.0,cur['entropy']-avg_ent+0.25*(avg_ent))))
        else: pred_strength=0.0
        action_steps=steps if concepts else 0; iters.append(base_iter_record(rid,name,'DDG-DA' if concepts else 'DDG-DA-WARMUP',before,clear_before,{'pred_strength':pred_strength,'history_size':len(concepts),'proxy_entropy':cur['entropy']}))
        pre=deepcopy(model.state_dict()); t0=time.time(); monitor.start()
        if concepts:
            replay_loader=_weighted_source_loader(stream_root,tokenizer,workers,replay_bs,replay_n,pred_strength,2027+rid); source_iter=infinite(replay_loader); _adapt_pseudo(model,tokenizer,train_loader,source_iter,eval_loader,clear_loader,device,action_steps,lr,0.7,lambda_l2,anchor,iter_every,rid,name,'DDG-DA',pred_strength,iters)
        after=eval_metrics(model,tokenizer,eval_loader,device,gen_batches); clear_after=eval_metrics(model,tokenizer,clear_loader,device,0); rollback=0
        if clear_after['eval_loss'] > clear_before['eval_loss'] + guard: model.load_state_dict(pre); after=before; clear_after=clear_before; rollback=1; action_steps=0
        monitor.stop(); elapsed=time.time()-t0; row=round_row(rid,name,'DDG-DA' if concepts else 'DDG-DA-WARMUP',action_steps,before,after,clear_before,clear_after,rollback,elapsed,monitor.summarize(),{'pred_strength':pred_strength,'history_size':len(concepts),'proxy_entropy':cur['entropy']})
        history.append(row); write_json(os.path.join(log_dir,'round_metrics.json'),history,backup=False); write_json(os.path.join(log_dir,'iteration_metrics.json'),iters,backup=False); logger.info(f'[round={rid}] {name} DDG strength={pred_strength:.3f} steps={action_steps} bleu={before["response_bleu"]:.4f}->{after["response_bleu"]:.4f}')
        concepts.append(cur)
    finish(log_dir,history,iters,num_cycles,windows,iter_every,{'ddg_steps':steps,'ddg_history_windows':hist_win})
if __name__=='__main__': main()
