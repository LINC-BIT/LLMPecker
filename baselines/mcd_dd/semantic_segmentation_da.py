
"""
MCD-DD aligned online baseline for semantic segmentation.

Each target window is represented by pooled SegFormer features. A lightweight
Maximum Concept Discrepancy detector is trained over recent sub-windows; when it
fires, pseudo-label adaptation with optional source replay is applied.
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Deque, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from utils.common.data_record import write_json
from utils.common.exp import get_res_save_dir
from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.semantic_segmentation.resource_monitor import NvidiaResourceMonitor
from baselines.risk_controller.semantic_segmentation_da import (
    DOMAINS,
    SEGFORMER_LOCAL_DEFAULT,
    SOURCE_CKPT_DEFAULT,
    SOURCE_ROOT_DEFAULT,
    _build_iter_eval_loader,
    _build_source_replay_loader,
    _build_window_loaders,
    _collect_cityscapes_stream_pairs,
    _infinite_iterator,
    _load_source_model,
    _seg_metrics,
)

set_random_seed(1)
torch.set_num_threads(4)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


class MCDEncoder(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, output_size), nn.Sigmoid())
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class MCDDriftDetector:
    def __init__(self, input_size: int, hidden_size: int, output_size: int, lr: float, epochs: int, k: int, m: int, eps_small: float, eps_big: float, temperature: float, lamb: float, percentile: float, device: torch.device):
        self.model = MCDEncoder(input_size, hidden_size, output_size).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.epochs = int(epochs); self.k = int(k); self.m = int(m)
        self.eps_small = float(eps_small); self.eps_big = float(eps_big); self.temperature = float(temperature); self.lamb = float(lamb); self.percentile = float(percentile); self.device = device

    def _generate_samples(self, sub_win_data: torch.Tensor) -> torch.Tensor:
        sub_win_size = max(int(sub_win_data.size(0)), 1)
        indices = torch.randint(0, sub_win_size, (self.m * self.k,))
        samples = sub_win_data[indices].clone().detach().requires_grad_(True)
        return samples.view(self.k, self.m, -1).to(self.device)

    @staticmethod
    def _compute_positive_loss(embeddings: torch.Tensor):
        diff = embeddings.unsqueeze(1) - embeddings.unsqueeze(0)
        norm_diff = torch.norm(diff, p=2, dim=2)
        mask = torch.triu(torch.ones_like(norm_diff), diagonal=1).bool()
        masked = norm_diff.masked_select(mask)
        return masked.mean(), masked

    @staticmethod
    def _compute_negative_loss(embeddings1: torch.Tensor, embeddings2: torch.Tensor):
        diff = embeddings1.unsqueeze(1) - embeddings2.unsqueeze(0)
        norm_diff = torch.norm(diff, p=2, dim=2)
        mask = torch.eye(norm_diff.size(0), dtype=torch.bool, device=norm_diff.device)
        return norm_diff.masked_select(~mask).mean()

    def _contrastive_loss(self, pos_losses: List[torch.Tensor], neg_losses: List[torch.Tensor]) -> torch.Tensor:
        exp_pos = torch.exp(torch.stack(pos_losses) / max(self.temperature, 1e-6))
        exp_neg = torch.exp(torch.stack(neg_losses) / max(self.temperature, 1e-6))
        return torch.log(exp_pos.sum() / (exp_pos.sum() + exp_neg.sum()))

    @staticmethod
    def _gradient_penalty(samples: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        grad = torch.autograd.grad(output, samples, grad_outputs=torch.ones_like(output), create_graph=True, retain_graph=True, only_inputs=True)[0]
        grad = grad.reshape(grad.size(0), -1)
        return ((torch.sqrt(torch.sum(grad ** 2, dim=1) + 1e-12) - 1.0) ** 2).mean()

    def train_window(self, sub_windows: List[torch.Tensor]) -> float:
        self.model.train()
        sub_samples = [self._generate_samples(sw) for sw in sub_windows]
        for _ in range(self.epochs):
            pos_losses = []; weak_neg_losses = []; gp_ref_samples = None; gp_ref_output = None
            for samples in sub_samples:
                embeddings = self.model(samples); emb_mean = embeddings.mean(dim=1)
                pos_loss, _ = self._compute_positive_loss(emb_mean); pos_losses.append(pos_loss)
                unchanged = samples[: max(self.k // 2, 1)]
                altered = samples[max(self.k // 2, 1):].clone() + torch.normal(0.0, self.eps_small, size=samples[max(self.k // 2, 1):].shape, device=self.device)
                if altered.numel() > 0:
                    weak_neg_losses.append(self._compute_negative_loss(self.model(unchanged).mean(dim=1), self.model(altered).mean(dim=1)))
                gp_ref_samples = samples; gp_ref_output = embeddings
            last_altered = sub_samples[-1].clone() + torch.normal(0.0, self.eps_big, size=sub_samples[-1].shape, device=self.device)
            strong_neg = self._compute_negative_loss(self.model(sub_samples[0]).mean(dim=1), self.model(last_altered).mean(dim=1))
            gp = self._gradient_penalty(gp_ref_samples, gp_ref_output)
            loss = self._contrastive_loss(pos_losses, weak_neg_losses + [strong_neg]) + self.lamb * gp
            self.optimizer.zero_grad(set_to_none=True); loss.backward(); self.optimizer.step()
        with torch.no_grad():
            all_pos = []
            for sw in sub_windows:
                emb = self.model(self._generate_samples(sw)).mean(dim=1)
                _, pos = self._compute_positive_loss(emb); all_pos.append(pos)
            return float(torch.quantile(torch.cat(all_pos), self.percentile).item())

    @torch.no_grad()
    def test_window(self, sub_windows: List[torch.Tensor]) -> List[float]:
        self.model.eval(); embeddings = []
        for sw in sub_windows:
            embeddings.append(self.model(self._generate_samples(sw)).mean(dim=1))
        last = embeddings[-1]
        return [float(self._compute_negative_loss(emb, last).item()) for emb in embeddings[:-1]]


def _pool_hidden(h: torch.Tensor) -> torch.Tensor:
    h = h.float()
    if h.ndim == 4:
        return h.flatten(2).mean(dim=2)
    if h.ndim == 3:
        return h.mean(dim=1)
    return h.reshape(h.shape[0], -1)


@torch.no_grad()
def _extract_window_features(model: nn.Module, loader, device: torch.device, use_amp: bool, max_batches: int) -> torch.Tensor:
    model.eval(); feats = []; n = 0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = model(pixel_values=x, output_hidden_states=True)
        hs = getattr(out, 'hidden_states', None)
        feat = _pool_hidden(hs[-1]) if hs is not None and len(hs) > 0 else _pool_hidden(out.logits)
        feats.append(F.normalize(feat, dim=1).detach().cpu())
        n += 1
        if max_batches > 0 and n >= max_batches:
            break
    return torch.cat(feats, dim=0).float() if feats else torch.empty((0, 1), dtype=torch.float32)


def _freeze_for_action(model: nn.Module, action_name: str):
    for p in model.parameters():
        p.requires_grad = False
    if action_name in {'A1', 'A2', 'A3'}:
        for p in model.decode_head.parameters():
            p.requires_grad = True
    stages = []
    if action_name == 'A2': stages = [3]
    if action_name == 'A3': stages = [2, 3]
    for sid in stages:
        for p in model.segformer.encoder.patch_embeddings[sid].parameters(): p.requires_grad = True
        for p in model.segformer.encoder.layer_norm[sid].parameters(): p.requires_grad = True
        for blk in model.segformer.encoder.block[sid]:
            for p in blk.parameters(): p.requires_grad = True


def _build_action_steps(action_name: str) -> int:
    return {'A0': int(os.environ.get('DA_A0_STEPS', '0')), 'A1': int(os.environ.get('DA_A1_STEPS', '6')), 'A2': int(os.environ.get('DA_A2_STEPS', '14')), 'A3': int(os.environ.get('DA_A3_STEPS', '24'))}[action_name]


def _choose_action(detected: bool, ratio: float) -> str:
    if not detected: return 'A0'
    if ratio >= float(os.environ.get('DA_MCDDD_A3_RATIO', '1.8')): return 'A3'
    if ratio >= float(os.environ.get('DA_MCDDD_A2_RATIO', '1.2')): return 'A2'
    return 'A1'


def _adapt(model, train_loader, iter_eval_loader, clear_guard_loader, device, action_name, num_steps, lr, source_replay_iter, lambda_src, anchor_params, lambda_l2, pseudo_thresh, entropy_weight, iter_eval_every, use_amp, rid, domain_name, drift_score, drift_threshold, iteration_history):
    if action_name == 'A0' or num_steps <= 0: return
    _freeze_for_action(model, action_name)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params: return
    opt = torch.optim.AdamW(params, lr=lr); scaler = torch.cuda.amp.GradScaler(enabled=use_amp); step = 0; model.train()
    while step < num_steps:
        for x, _ in train_loader:
            x = x.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                with torch.no_grad():
                    warm = model(pixel_values=x).logits; prob = torch.softmax(warm, dim=1); conf, pseudo = prob.max(dim=1)
                logits = model(pixel_values=x).logits; mask = conf > pseudo_thresh
                if mask.any(): loss_t = F.cross_entropy(logits, pseudo, reduction='none')[mask].mean()
                else:
                    p = torch.softmax(logits, dim=1); loss_t = entropy_weight * (-(p * p.clamp_min(1e-8).log()).sum(dim=1)).mean()
                loss_src = torch.zeros((), device=device)
                if source_replay_iter is not None and lambda_src > 0.0:
                    xs, ys = next(source_replay_iter); xs = xs.to(device, non_blocking=True); ys = ys.to(device, non_blocking=True)
                    loss_src = model(pixel_values=xs, labels=ys).loss
                loss_l2 = torch.zeros((), device=device)
                if lambda_l2 > 0.0:
                    for name, p_cur in model.named_parameters():
                        if p_cur.requires_grad: loss_l2 = loss_l2 + (p_cur - anchor_params[name]).pow(2).mean()
                loss = loss_t + lambda_src * loss_src + lambda_l2 * loss_l2
            opt.zero_grad(set_to_none=True)
            if use_amp: scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else: loss.backward(); opt.step()
            step += 1
            if step % max(iter_eval_every, 1) == 0 or step >= num_steps:
                miou, pixacc = _seg_metrics(model, iter_eval_loader, device, use_amp=use_amp); cmiou, _ = _seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
                iteration_history.append({'round': rid, 'target_domain': domain_name, 'action': action_name, 'adapt_iter': step, 'drift_score': drift_score, 'drift_threshold': drift_threshold, 'loss_total': float(loss.detach().item()), 'loss_t': float(loss_t.detach().item()), 'loss_src': float(loss_src.detach().item()), 'loss_l2': float(loss_l2.detach().item()), 'iter_after_miou': miou, 'iter_after_pixacc': pixacc, 'iter_clear_after_miou': cmiou, 'rollback': 0})
            if step >= num_steps: break


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); gpu_idx = int(os.environ.get('DA_GPU_IDX', '0'))
    out_tag = os.environ.get('DA_TAG', 'mcddd-seg'); num_cycles = int(os.environ.get('DA_NUM_CYCLES', '3')); windows_per_domain = int(os.environ.get('DA_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_BATCH_SIZE', '2')); workers = int(os.environ.get('DA_NUM_WORKERS', '8')); train_samples = int(os.environ.get('DA_TRAIN_SAMPLES_PER_WINDOW', '200')); eval_samples = int(os.environ.get('DA_EVAL_SAMPLES_PER_WINDOW', '180'))
    lr = float(os.environ.get('DA_LR', '2e-5')); source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT); source_root = os.environ.get('DA_SOURCE_ROOT', SOURCE_ROOT_DEFAULT); segformer_dir = os.environ.get('DA_SEGFORMER_DIR', SEGFORMER_LOCAL_DEFAULT)
    use_source_replay = os.environ.get('DA_USE_SOURCE_REPLAY', '1') == '1'; source_replay_samples = int(os.environ.get('DA_SOURCE_REPLAY_SAMPLES', '512')); source_replay_bs = int(os.environ.get('DA_SOURCE_REPLAY_BATCH', '2'))
    lambda_src = float(os.environ.get('DA_LAMBDA_SRC', '0.6')); lambda_l2 = float(os.environ.get('DA_LAMBDA_L2', '1e-4')); pseudo_thresh = float(os.environ.get('DA_PSEUDO_THRESH', '0.80')); entropy_weight = float(os.environ.get('DA_ENTROPY_WEIGHT', '0.05')); clear_guard_max_drop = float(os.environ.get('DA_CLEAR_GUARD_MAX_DROP', '0.02'))
    iter_eval_every = int(os.environ.get('DA_ITER_EVAL_EVERY', '5')); iter_eval_samples = int(os.environ.get('DA_ITER_EVAL_SAMPLES', '64')); clear_guard_samples = int(os.environ.get('DA_CLEAR_GUARD_SAMPLES', '64'))
    use_amp = os.environ.get('DA_USE_AMP', '1') == '1' and device.type == 'cuda'; cache_target = os.environ.get('DA_CACHE_TARGET_WINDOWS', '1') == '1'; cache_eval = os.environ.get('DA_CACHE_EVAL_WINDOWS', '1') == '1'; cache_source = os.environ.get('DA_CACHE_SOURCE_REPLAY', '0') == '1'
    base_h = int(os.environ.get('DA_IMAGE_H', '512')); base_w = int(os.environ.get('DA_IMAGE_W', '1024')); train_h = int(os.environ.get('DA_TRAIN_IMAGE_H', str(base_h))); train_w = int(os.environ.get('DA_TRAIN_IMAGE_W', str(base_w))); eval_h = int(os.environ.get('DA_EVAL_IMAGE_H', str(base_h))); eval_w = int(os.environ.get('DA_EVAL_IMAGE_W', str(base_w)))
    subwins = int(os.environ.get('DA_MCDDD_SUBWINDOW_NUM', '4')); feat_batches = int(os.environ.get('DA_MCDDD_FEATURE_BATCHES', '3')); m = int(os.environ.get('DA_MCDDD_M', '16')); k = int(os.environ.get('DA_MCDDD_K', '8')); epochs = int(os.environ.get('DA_MCDDD_EPOCHS', '1'))
    model = _load_source_model(source_ckpt, segformer_dir, device); anchor_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    # SegFormer-B2 hidden dimension at the last stage is 512.
    detector = MCDDriftDetector(512, int(os.environ.get('DA_MCDDD_HIDDEN_SIZE', '160')), int(os.environ.get('DA_MCDDD_OUTPUT_SIZE', '96')), float(os.environ.get('DA_MCDDD_LR', '0.005')), epochs, k, m, float(os.environ.get('DA_MCDDD_EPS_SMALL', '0.05')), float(os.environ.get('DA_MCDDD_EPS_BIG', '0.25')), float(os.environ.get('DA_MCDDD_TEMPERATURE', '0.1')), float(os.environ.get('DA_MCDDD_LAMB', '1.0')), float(os.environ.get('DA_MCDDD_PERCENTILE', '0.95')), device)
    monitor = NvidiaResourceMonitor(gpu_idx=gpu_idx, interval_s=1.0); source_replay_iter = None
    if use_source_replay:
        source_replay_iter = _infinite_iterator(_build_source_replay_loader(source_root, source_replay_samples, source_replay_bs, workers, 2027, (train_h, train_w), cache_source))
    log_dir = get_res_save_dir(__file__, tag=out_tag); Path(log_dir).mkdir(parents=True, exist_ok=True); history=[]; iteration_history=[]
    clear_pairs_n = len(_collect_cityscapes_stream_pairs('clear')); _, clear_guard_loader = _build_window_loaders('clear', min(train_samples, 120), min(max(clear_guard_samples, 1), clear_pairs_n), bs, workers, 42, (train_h, train_w), (eval_h, eval_w), False, cache_eval)
    feature_history: Deque[torch.Tensor] = deque(maxlen=subwins); threshold_prev: Optional[float] = None
    stream_domains = [d for _ in range(num_cycles) for d in DOMAINS for _w in range(windows_per_domain)]
    for rid, domain in enumerate(stream_domains):
        domain_name=f'Cityscapes-{domain}'; seed=1000+rid; train_loader, eval_loader = _build_window_loaders(domain, train_samples, eval_samples, bs, workers, seed, (train_h, train_w), (eval_h, eval_w), cache_target, cache_eval); iter_eval_loader = _build_iter_eval_loader(eval_loader, iter_eval_samples, seed+29)
        before_miou,before_pixacc=_seg_metrics(model, eval_loader, device, use_amp=use_amp); clear_before,_=_seg_metrics(model, clear_guard_loader, device, use_amp=use_amp)
        feats = _extract_window_features(model, train_loader, device, use_amp, feat_batches); feature_history.append(feats)
        detected=False; drift_score=0.0; drift_max=0.0; ratio=0.0; window_ready=len(feature_history)==subwins
        if window_ready and threshold_prev is not None:
            dists = detector.test_window(list(feature_history)); drift_score=float(dists[-1]) if dists else 0.0; drift_max=float(max(dists)) if dists else 0.0; ratio=float(drift_score/max(threshold_prev,1e-6)); detected=drift_score>threshold_prev
        action_name=_choose_action(detected, ratio); action_steps=_build_action_steps(action_name)
        iteration_history.append({'round':rid,'target_domain':domain_name,'action':action_name,'adapt_iter':0,'drift_score':drift_score,'drift_threshold':float(threshold_prev or 0.0),'loss_total':0.0,'loss_t':0.0,'loss_src':0.0,'loss_l2':0.0,'iter_after_miou':before_miou,'iter_after_pixacc':before_pixacc,'iter_clear_after_miou':clear_before,'rollback':0})
        pre_state=deepcopy(model.state_dict()); t0=time.time(); monitor.start()
        _adapt(model, train_loader, iter_eval_loader, clear_guard_loader, device, action_name, action_steps, lr, source_replay_iter, lambda_src, anchor_params, lambda_l2, pseudo_thresh, entropy_weight, iter_eval_every, use_amp, rid, domain_name, drift_score, float(threshold_prev or 0.0), iteration_history)
        after_miou,after_pixacc=_seg_metrics(model, eval_loader, device, use_amp=use_amp); clear_after,_=_seg_metrics(model, clear_guard_loader, device, use_amp=use_amp); rollback=0
        if clear_after < clear_before - clear_guard_max_drop:
            model.load_state_dict(pre_state); after_miou,after_pixacc=_seg_metrics(model, eval_loader, device, use_amp=use_amp); clear_after,_=_seg_metrics(model, clear_guard_loader, device, use_amp=use_amp); rollback=1
        monitor.stop(); elapsed=time.time()-t0; res_m=monitor.summarize(); delta=after_miou-before_miou
        if window_ready: threshold_prev = detector.train_window(list(feature_history))
        row={'round':rid,'target_domain':domain_name,'action':action_name,'action_steps':action_steps,'detected':int(detected),'window_ready':int(window_ready),'drift_score':drift_score,'drift_score_max':drift_max,'drift_threshold':float(threshold_prev or 0.0),'drift_ratio':ratio,'before_miou':before_miou,'after_miou':after_miou,'delta_miou':delta,'before_pixacc':before_pixacc,'after_pixacc':after_pixacc,'clear_before_miou':clear_before,'clear_after_miou':clear_after,'rollback':rollback,'retraining_time_s':elapsed,**res_m}
        history.append(row); write_json(os.path.join(log_dir,'round_metrics.json'),history,backup=False); write_json(os.path.join(log_dir,'iteration_metrics.json'),iteration_history,backup=False); logger.info(f'[round={rid}] {domain_name} detected={detected} action={action_name} score={drift_score:.4f} th={float(threshold_prev or 0):.4f} mIoU={before_miou:.4f}->{after_miou:.4f}')
    if history:
        with open(os.path.join(log_dir,'round_metrics.csv'),'w',newline='',encoding='utf-8') as f: writer=csv.DictWriter(f,fieldnames=list(history[0].keys())); writer.writeheader(); writer.writerows(history)
    if iteration_history:
        with open(os.path.join(log_dir,'iteration_metrics.csv'),'w',newline='',encoding='utf-8') as f: writer=csv.DictWriter(f,fieldnames=list(iteration_history[0].keys())); writer.writeheader(); writer.writerows(iteration_history)
    summary={'num_rounds':len(history),'num_cycles':num_cycles,'windows_per_domain':windows_per_domain,'avg_before_miou':float(sum(h['before_miou'] for h in history)/max(len(history),1)),'avg_after_miou':float(sum(h['after_miou'] for h in history)/max(len(history),1)),'avg_delta_miou':float(sum(h['delta_miou'] for h in history)/max(len(history),1)),'num_detected':int(sum(h['detected'] for h in history)),'total_energy_j':float(sum(h['energy_j'] for h in history)),'avg_gpu_mem_mb':float(sum(h['avg_gpu_mem_mb'] for h in history)/max(len(history),1)),'num_iteration_records':len(iteration_history),'mcddd_subwindows':subwins,'mcddd_feature_batches':feat_batches,'use_amp':int(use_amp),'train_resize_hw':[train_h,train_w],'eval_resize_hw':[eval_h,eval_w]}
    Path(os.path.join(log_dir,'summary.json')).write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print('Experiment done.'); print(f'log_dir={log_dir}'); print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
