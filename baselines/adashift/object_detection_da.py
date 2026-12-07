from __future__ import annotations

import csv
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir

from applications.object_detection.bdd100k import (
    BDDDetectionDataset,
    collate_fn,
    compute_window_features,
    evaluate_map50,
    make_detector,
    make_pseudo_targets,
    move_targets_to_device,
    optimizer_for_trainable,
    seed_all,
    set_trainable_components,
)
from applications.object_detection.resource_monitor import NvidiaResourceMonitor

WORK_ROOT = Path(os.environ.get('DA_BDD_WORK_ROOT', 'data/streams/bdd100k'))
SOURCE_CKPT = Path(os.environ.get('DA_SOURCE_CKPT', 'checkpoints/object_detection/source_fasterrcnn_bdd_daytime.pt'))
TARGET_DOMAINS = [x.strip() for x in os.environ.get('DA_TARGET_DOMAINS', 'cloudy,rain,snow,night').split(',') if x.strip()]


def _infer_detector_arch(state: Dict[str, torch.Tensor]) -> str:
    keys = list(state.keys())
    if any(k.startswith('backbone.body.0.0.') or '.block.' in k for k in keys):
        return 'mobilenet_v3_fpn'
    return 'resnet50_fpn'


def _load_model(device: torch.device):
    if not SOURCE_CKPT.exists():
        raise FileNotFoundError(f'source checkpoint not found: {SOURCE_CKPT}')
    ckpt = torch.load(SOURCE_CKPT, map_location='cpu')
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    arch = os.environ.get('DA_DET_ARCH') or _infer_detector_arch(state)
    model = make_detector(arch=arch).to(device)
    model.load_state_dict(state, strict=True)
    print(f'loaded detector: arch={arch}, ckpt={SOURCE_CKPT}')
    return model


def _make_loader(manifest: Path, domain: str, limit: int, batch_size: int, resize_short: int, max_size: int, unlabeled: bool, seed: int, workers: int, shuffle=None):
    ds = BDDDetectionDataset(manifest, domains=[domain], resize_short=resize_short, max_size=max_size, unlabeled=unlabeled, limit=limit, shuffle_seed=seed)
    if shuffle is None:
        shuffle = unlabeled
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers, collate_fn=collate_fn)


def _append_iter(history: List[Dict[str, object]], round_id: int, domain: str, action: str, components: Sequence[str], adapt_iter: int, metrics: Dict[str, float], **extra) -> None:
    row = {
        'round': int(round_id), 'target_domain': domain, 'action': action, 'components': '+'.join(components), 'adapt_iter': int(adapt_iter),
        'robust_risk': float(extra.pop('robust_risk', 0.0)), 'loss_total': float(extra.pop('loss_total', 0.0)),
        'loss_pseudo': float(extra.pop('loss_pseudo', 0.0)), 'loss_src': float(extra.pop('loss_src', 0.0)),
        'pseudo_ratio': float(extra.pop('pseudo_ratio', 0.0)), 'pseudo_score': float(extra.pop('pseudo_score', 0.0)),
        'iter_after_map50': float(metrics['map50']), 'num_eval_images': float(metrics.get('num_eval_images', 0.0)),
        'rollback': int(extra.pop('rollback', 0)),
    }
    row.update(extra); history.append(row)


def _write_outputs(res_dir: Path, rows: List[Dict[str, object]], iteration_history: List[Dict[str, object]], summary_extra: Dict[str, object]) -> None:
    if rows:
        with (res_dir / 'round_metrics.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)
    if iteration_history:
        fieldnames = list(dict.fromkeys(k for row in iteration_history for k in row.keys()))
        with (res_dir / 'iteration_metrics.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames); writer.writeheader(); writer.writerows(iteration_history)
    write_json(str(res_dir / 'round_metrics.json'), rows, backup=False)
    write_json(str(res_dir / 'iteration_metrics.json'), iteration_history, backup=False)
    summary = {'source_ckpt': str(SOURCE_CKPT), 'target_domains': TARGET_DOMAINS, 'num_rounds': len(rows), 'num_iteration_records': len(iteration_history), 'mean_before_map50': float(np.mean([r['before_map50'] for r in rows])) if rows else 0.0, 'mean_after_map50': float(np.mean([r['after_map50'] for r in rows])) if rows else 0.0, 'last_after_map50': float(rows[-1]['after_map50']) if rows else 0.0, 'result_dir': str(res_dir), **summary_extra}
    write_json(str(res_dir / 'summary.json'), summary, backup=False)
    print(f'result_dir={res_dir}'); print(json.dumps(summary, ensure_ascii=False, indent=2))


def _env_common():
    seed = int(os.environ.get('DA_SEED', '1')); seed_all(seed); torch.set_num_threads(int(os.environ.get('DA_TORCH_THREADS', '4')))
    return {'seed': seed, 'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu'), 'train_manifest': Path(os.environ.get('DA_TRAIN_MANIFEST', str(WORK_ROOT / 'manifests' / 'train_manifest.json'))), 'val_manifest': Path(os.environ.get('DA_VAL_MANIFEST', str(WORK_ROOT / 'manifests' / 'val_manifest.json'))), 'resize_short': int(os.environ.get('DA_DET_RESIZE_SHORT', '480')), 'max_size': int(os.environ.get('DA_DET_MAX_SIZE', '800')), 'batch_size': int(os.environ.get('DA_BATCH_SIZE', '2')), 'workers': int(os.environ.get('DA_NUM_WORKERS', '2')), 'num_cycles': int(os.environ.get('DA_NUM_CYCLES', '5')), 'windows_per_domain': int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2')), 'train_limit': int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '120')), 'eval_limit': int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '120')), 'gpu_idx': int(os.environ.get('DA_GPU_IDX', '0'))}


def _window_feature_tensor(model, loader, device, max_batches: int) -> torch.Tensor:
    z = compute_window_features(model, loader, device, max_batches=max_batches)
    return torch.as_tensor(z, dtype=torch.float32, device=device).view(1, -1)


def _rbf_mmd(x: torch.Tensor, y: torch.Tensor, gamma: float) -> torch.Tensor:
    xx = torch.cdist(x, x).pow(2); yy = torch.cdist(y, y).pow(2); xy = torch.cdist(x, y).pow(2)
    return torch.exp(-gamma * xx).mean() + torch.exp(-gamma * yy).mean() - 2.0 * torch.exp(-gamma * xy).mean()


def _pseudo_adapt(model, train_loader, eval_loader, device, comps, steps, lr, pseudo_thr, iter_eval_every, rid, domain, hist):
    set_trainable_components(model, comps); opt=optimizer_for_trainable(model,lr=lr)
    if opt is None or steps<=0: return {'loss_total':0.0,'loss_pseudo':0.0,'pseudo_ratio':0.0,'pseudo_score':0.0}
    it=iter(train_loader); total=ratio_total=score_total=0.0; done=0
    for step in range(1,steps+1):
        try: images,_=next(it)
        except StopIteration: it=iter(train_loader); images,_=next(it)
        images=[x.to(device) for x in images]; model.eval()
        with torch.no_grad(): preds=model(images); targets,ratio,score=make_pseudo_targets(preds,images,pseudo_thr)
        loss_value=0.0
        if sum(int(t['labels'].numel()) for t in targets)>0:
            model.train(); loss=sum(v for v in model(images,targets).values()); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.0); opt.step(); loss_value=float(loss.detach().cpu()); total+=loss_value
        ratio_total+=ratio; score_total+=score; done+=1
        if step%iter_eval_every==0 or step==steps:
            metrics=evaluate_map50(model,eval_loader,device); _append_iter(hist,rid,domain,'AdaShift',comps,step,metrics,loss_total=loss_value,loss_pseudo=loss_value,pseudo_ratio=ratio,pseudo_score=score)
    return {'loss_total':total/max(done,1),'loss_pseudo':total/max(done,1),'loss_src':0.0,'pseudo_ratio':ratio_total/max(done,1),'pseudo_score':score_total/max(done,1)}


def main():
    cfg=_env_common(); device=cfg['device']; tag=os.environ.get('DA_TAG','adashift-det-bdd')
    steps=int(os.environ.get('DA_ADASHIFT_STEPS', os.environ.get('DA_A2_STEPS','12'))); iter_eval_every=int(os.environ.get('DA_ITER_EVAL_EVERY','3'))
    lr=float(os.environ.get('DA_LR','0.0005')); pseudo_thr=float(os.environ.get('DA_PSEUDO_THRESH','0.30')); trigger_th=float(os.environ.get('DA_ADASHIFT_TRIGGER_TH','0.10'))
    res_dir=Path(get_res_save_dir(__file__,tag=tag)); res_dir.mkdir(parents=True,exist_ok=True); model=_load_model(device); monitor=NvidiaResourceMonitor(gpu_idx=cfg['gpu_idx'],interval_s=1.0)
    rows=[]; hist=[]; embeds:Deque[torch.Tensor]=deque(maxlen=int(os.environ.get('DA_ADASHIFT_MAX_STATES','4'))); rid=0
    for cycle in range(cfg['num_cycles']):
      for domain in TARGET_DOMAINS:
       for w in range(cfg['windows_per_domain']):
        rid+=1; ss=cfg['seed']+cycle*1000+TARGET_DOMAINS.index(domain)*100+w
        train=_make_loader(cfg['train_manifest'],domain,cfg['train_limit'],cfg['batch_size'],cfg['resize_short'],cfg['max_size'],True,ss,cfg['workers'])
        eval_loader=_make_loader(cfg['val_manifest'],domain,cfg['eval_limit'],cfg['batch_size'],cfg['resize_short'],cfg['max_size'],False,ss+17,cfg['workers'])
        before=evaluate_map50(model,eval_loader,device); emb=_window_feature_tensor(model,train,device,int(os.environ.get('DA_FEATURE_MAX_BATCHES','4')))
        dist=float(torch.norm(emb-embeds[-1]).item()) if embeds else 1.0; comps=['roi_heads'] if dist<trigger_th else ['roi_heads','rpn']; action_steps=0 if dist<trigger_th*0.5 else steps
        _append_iter(hist,rid,domain,'AdaShift',comps,0,before,env_distance=dist)
        monitor.start(); t0=time.time(); adapt=_pseudo_adapt(model,train,eval_loader,device,comps,action_steps,lr,pseudo_thr,iter_eval_every,rid,domain,hist); monitor.stop(); elapsed=time.time()-t0; resource=monitor.summarize()
        after=evaluate_map50(model,eval_loader,device); _append_iter(hist,rid,domain,'AdaShift',comps,action_steps,after,loss_total=adapt['loss_total'],loss_pseudo=adapt['loss_pseudo'],pseudo_ratio=adapt['pseudo_ratio'],pseudo_score=adapt['pseudo_score'],env_distance=dist)
        rows.append({'round':rid,'cycle':cycle,'window_in_domain':w,'domain':domain,'action':'AdaShift','components':'+'.join(comps),'steps':action_steps,'before_map50':float(before['map50']),'after_map50':float(after['map50']),'delta_map50':float(after['map50']-before['map50']),'severity':dist,'risk_mean':0.0,'uncertainty':0.0,'novelty':dist,'risk_score':dist,'robust_risk':dist,**adapt,'rollback':0,'retraining_time_s':float(elapsed),**resource,'env_distance':dist}); print(json.dumps(rows[-1],ensure_ascii=False)); embeds.append(emb.detach())
    _write_outputs(res_dir,rows,hist,{'steps':steps,'iter_eval_every':iter_eval_every,'trigger_th':trigger_th})
if __name__=='__main__': main()
