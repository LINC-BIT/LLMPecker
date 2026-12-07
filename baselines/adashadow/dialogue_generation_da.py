from __future__ import annotations

import os, sys, time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed
from applications.dialogue_generation.da_baselines import *

set_random_seed(1); torch.set_num_threads(4)

@torch.no_grad()
def _score_layers(model, loader, device, candidate_layers, max_batches):
    model.eval(); scores={int(i):0.0 for i in candidate_layers}; batches=0; uncert=[]
    for batch in loader:
        if batches >= max_batches: break
        out=model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device), output_hidden_states=True)
        logits=out.logits; ent=entropy_from_logits(logits) / np.log(max(logits.shape[-1],2)); mask=batch['labels'].to(device).ne(-100)
        u=float(ent[mask].mean().item()) if mask.any() else float(ent.mean().item()); uncert.append(u)
        hs=out.hidden_states
        for idx in candidate_layers:
            if idx + 1 < len(hs): scores[int(idx)] += float((hs[idx+1]-hs[idx]).float().norm(dim=-1).mean().item() * u)
        batches += 1
    denom=max(batches,1); return {k:v/denom for k,v in scores.items()}, float(np.mean(uncert)) if uncert else 0.0

def _select(scores, sigma, topk):
    if not scores: return []
    k = min(int(topk), len(scores)) if int(topk)>0 else max(1, int(round(len(scores)*float(sigma))))
    return [i for i,_ in sorted(scores.items(), key=lambda kv:(-kv[1], kv[0]))[:k]]

def _adapt(model, tokenizer, train_loader, eval_loader, clear_loader, device, steps, lr, adapt_bs, iter_every, rid, name, selected, scores, hist):
    if steps <= 0 or not selected: return
    set_lora_layers_trainable(model, selected); params=[p for p in model.parameters() if p.requires_grad]
    if not params: return
    loader=torch.utils.data.DataLoader(train_loader.dataset,batch_size=adapt_bs,shuffle=True,num_workers=0,collate_fn=train_loader.collate_fn)
    opt=torch.optim.AdamW(params, lr=lr); step=0; selected_s=','.join(str(x) for x in selected)
    while step < steps:
        for batch in loader:
            loss=entropy_loss(model,batch,device); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step+=1
            if step % max(iter_every,1)==0 or step==steps:
                m=eval_metrics(model,tokenizer,eval_loader,device,int(os.environ.get('DA_ITER_GEN_BATCHES','0'))); c=eval_metrics(model,tokenizer,clear_loader,device,0)
                hist.append({'round':rid,'target_domain':name,'action':'AdaShadow','adapt_iter':step,'loss_total':float(loss.detach().item()),'loss_entropy':float(loss.detach().item()),'iter_after_loss':m['eval_loss'],'iter_after_ppl':m['eval_ppl'],'iter_after_bleu':m['response_bleu'],'iter_after_f1':m['response_f1'],'iter_clear_after_loss':c['eval_loss'],'rollback':0,'num_selected_blocks':len(selected),'selected_blocks':selected_s,'mean_block_score':float(np.mean(list(scores.values()))) if scores else 0.0})
            if step >= steps: break

def main():
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); gpu_idx=int(os.environ.get('DA_GPU_IDX','0'))
    tag=os.environ.get('DA_TAG','adashadow-dg'); num_cycles=int(os.environ.get('DA_NUM_CYCLES','5')); windows=int(os.environ.get('DA_WINDOWS_PER_DOMAIN','2'))
    bs=int(os.environ.get('DA_BATCH_SIZE','1')); workers=int(os.environ.get('DA_NUM_WORKERS','0')); train_n=int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW','32')); eval_n=int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW','32'))
    steps=int(os.environ.get('DA_ADASHADOW_STEPS', os.environ.get('DA_A2_STEPS','16'))); lr=float(os.environ.get('DA_ADASHADOW_LR',os.environ.get('DA_LR','1e-4'))); iter_every=int(os.environ.get('DA_ITER_EVAL_EVERY','5')); gen_batches=int(os.environ.get('DA_EVAL_GEN_BATCHES','2'))
    sigma=float(os.environ.get('DA_ADASHADOW_SIGMA','0.33')); topk=int(os.environ.get('DA_ADASHADOW_SELECT_TOPK','0')); score_batches=int(os.environ.get('DA_ADASHADOW_SCORE_BATCHES','2')); adapt_bs=int(os.environ.get('DA_ADASHADOW_BATCH_SIZE',str(bs))); guard=float(os.environ.get('DA_CLEAR_GUARD_MAX_LOSS_INCREASE','0.25'))
    stream_root=os.environ.get('DA_DG_STREAM_ROOT', STREAM_ROOT_DEFAULT); model,tokenizer=load_model_tokenizer(True); model.to(device); n_layers=layer_count(model); last_n=int(os.environ.get('DA_ADASHADOW_LAST_N','8')); candidates=list(range(max(0,n_layers-last_n),n_layers))
    monitor=NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0); log_dir=get_res_save_dir(__file__, tag=tag); Path(log_dir).mkdir(parents=True, exist_ok=True); history=[]; iters=[]; clear_loader=make_loader(stream_root,'hotel',int(os.environ.get('DA_CLEAR_GUARD_SAMPLES',str(max(eval_n,64)))),bs,workers,42,tokenizer,False)
    for rid,domain in enumerate(stream_domains(num_cycles,windows)):
        name=f'MultiWOZ-{domain}'; seed=1000+rid; train_loader=make_loader(stream_root,domain,train_n,bs,workers,seed,tokenizer,True); eval_loader=make_loader(stream_root,domain,eval_n,bs,workers,seed+13,tokenizer,False)
        before=eval_metrics(model,tokenizer,eval_loader,device,gen_batches); clear_before=eval_metrics(model,tokenizer,clear_loader,device,0); scores,unc=_score_layers(model,train_loader,device,candidates,score_batches); selected=_select(scores,sigma,topk); iters.append(base_iter_record(rid,name,'AdaShadow',before,clear_before,{'num_selected_blocks':len(selected),'selected_blocks':','.join(str(x) for x in selected),'mean_block_score':float(np.mean(list(scores.values()))) if scores else 0.0}))
        pre=deepcopy(model.state_dict()); t0=time.time(); monitor.start(); _adapt(model,tokenizer,train_loader,eval_loader,clear_loader,device,steps,lr,adapt_bs,iter_every,rid,name,selected,scores,iters); after=eval_metrics(model,tokenizer,eval_loader,device,gen_batches); clear_after=eval_metrics(model,tokenizer,clear_loader,device,0); rollback=0
        if clear_after['eval_loss'] > clear_before['eval_loss'] + guard: model.load_state_dict(pre); after=before; clear_after=clear_before; rollback=1
        monitor.stop(); elapsed=time.time()-t0; row=round_row(rid,name,'AdaShadow',0 if rollback else steps,before,after,clear_before,clear_after,rollback,elapsed,monitor.summarize(),{'uncertainty':unc,'candidate_blocks':','.join(str(x) for x in candidates),'selected_blocks':','.join(str(x) for x in selected),'num_selected_blocks':len(selected),'mean_block_score':float(np.mean(list(scores.values()))) if scores else 0.0,'selection_sigma':sigma})
        history.append(row); write_json(os.path.join(log_dir,'round_metrics.json'),history,backup=False); write_json(os.path.join(log_dir,'iteration_metrics.json'),iters,backup=False); logger.info(f'[round={rid}] {name} AdaShadow blocks={selected} bleu={before["response_bleu"]:.4f}->{after["response_bleu"]:.4f} rollback={rollback}')
    finish(log_dir,history,iters,num_cycles,windows,iter_every,{'adashadow_steps':steps,'adashadow_sigma':sigma})
if __name__=='__main__': main()
