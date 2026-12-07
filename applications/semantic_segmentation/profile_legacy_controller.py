
"""
Build offline risk prior for semantic-segmentation drift adaptation.

This does not train or re-train the source model. It loads the existing source
SegFormer checkpoint, extracts window representations from the Cityscapes stream,
measures source-model mIoU as historical performance, constructs drift severity
and future degradation targets, and writes offline_prior.json for the risk-controller runner.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors

from applications.semantic_segmentation.controller import (  # noqa: E402
    ACTION_SPACE,
    DEFAULT_COMPONENT_PRIORS,
    DEFAULT_PRIOR_PATH,
    FEATURE_NAMES,
)
from baselines.risk_controller.semantic_segmentation_da import (  # noqa: E402
    DOMAINS,
    SEGFORMER_LOCAL_DEFAULT,
    SOURCE_CKPT_DEFAULT,
    _build_window_loaders,
    _extract_window_representation,
    _load_source_model,
    _seg_metrics,
)


def _norm_z(z: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (z - mean) / np.maximum(std, 1e-4)


def _severity(cur: np.ndarray, prev: np.ndarray | None, mean: np.ndarray, std: np.ndarray, domain_changed: bool) -> float:
    if prev is None:
        return 0.0
    cur_n = _norm_z(cur, mean, std)
    prev_n = _norm_z(prev, mean, std)
    feature_shift = float(np.linalg.norm(cur_n - prev_n) / np.sqrt(max(cur_n.size, 1)))
    hist_shift = float(abs(cur[9] - prev[9]) + abs(cur[6] - prev[6]) + abs(cur[7] - prev[7]))
    domain_bonus = 0.08 if domain_changed else 0.0
    return float(np.clip(feature_shift / (feature_shift + 1.0) + 0.20 * min(1.0, hist_shift) + domain_bonus, 0.0, 1.0))


def _safe_quantile(values: List[float], q: float, default: float) -> float:
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(default)
    return float(np.quantile(arr, q))


def main() -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source_ckpt = os.environ.get('DA_SOURCE_CKPT', SOURCE_CKPT_DEFAULT)
    segformer_dir = os.environ.get('DA_SEGFORMER_DIR', SEGFORMER_LOCAL_DEFAULT)
    out_path = Path(os.environ.get('DA_OFFLINE_PRIOR_OUT', str(DEFAULT_PRIOR_PATH)))
    metrics_out = out_path.with_suffix('.window_metrics.csv')

    num_cycles = int(os.environ.get('DA_OFFLINE_NUM_CYCLES', '5'))
    windows_per_domain = int(os.environ.get('DA_OFFLINE_WINDOWS_PER_DOMAIN', '2'))
    bs = int(os.environ.get('DA_OFFLINE_BATCH_SIZE', os.environ.get('DA_BATCH_SIZE', '4')))
    workers = int(os.environ.get('DA_OFFLINE_NUM_WORKERS', os.environ.get('DA_NUM_WORKERS', '4')))
    train_samples = int(os.environ.get('DA_OFFLINE_TRAIN_SAMPLES_PER_WINDOW', '96'))
    eval_samples = int(os.environ.get('DA_OFFLINE_EVAL_SAMPLES_PER_WINDOW', '96'))
    repr_batches = int(os.environ.get('DA_OFFLINE_WINDOW_REPR_BATCHES', '3'))
    image_h = int(os.environ.get('DA_OFFLINE_IMAGE_H', os.environ.get('DA_IMAGE_H', '384')))
    image_w = int(os.environ.get('DA_OFFLINE_IMAGE_W', os.environ.get('DA_IMAGE_W', '768')))
    use_amp = os.environ.get('DA_USE_AMP', '1') == '1' and device.type == 'cuda'

    model = _load_source_model(source_ckpt, segformer_dir, device)
    stream_domains: List[str] = []
    for _ in range(num_cycles):
        for d in DOMAINS:
            for _w in range(windows_per_domain):
                stream_domains.append(d)

    rows: List[Dict[str, object]] = []
    z_list: List[List[float]] = []
    q_list: List[float] = []
    for rid, domain in enumerate(stream_domains):
        seed = 4000 + rid
        train_loader, eval_loader = _build_window_loaders(
            domain=domain,
            train_n=train_samples,
            eval_n=eval_samples,
            bs=bs,
            workers=workers,
            seed=seed,
            train_resize_hw=(image_h, image_w),
            eval_resize_hw=(image_h, image_w),
            cache_train=False,
            cache_eval=False,
        )
        z = _extract_window_representation(model, train_loader, device, use_amp=use_amp, max_batches=repr_batches)
        miou, pixacc = _seg_metrics(model, eval_loader, device, use_amp=use_amp)
        z_list.append(z)
        q_list.append(float(miou))
        rows.append({'round': rid, 'target_domain': f'Cityscapes-{domain}', 'source_miou': float(miou), 'source_pixacc': float(pixacc)})
        print(f'[offline] round={rid:03d} domain={domain} source_mIoU={miou:.4f}')

    z_arr = np.asarray(z_list, dtype=np.float32)
    q_arr = np.asarray(q_list, dtype=np.float32)
    feature_mean = z_arr.mean(axis=0)
    feature_std = np.maximum(z_arr.std(axis=0), 1e-4)

    z_norm = _norm_z(z_arr, feature_mean, feature_std)
    nn = NearestNeighbors(n_neighbors=min(3, len(z_norm)), metric='euclidean').fit(z_norm)
    dist, _ = nn.kneighbors(z_norm, return_distance=True)
    raw_novelty = dist[:, 1:].mean(axis=1) if dist.shape[1] > 1 else dist.mean(axis=1)
    tau_novelty = _safe_quantile(raw_novelty.tolist(), 0.75, 0.30)
    novelty = raw_novelty / (raw_novelty + tau_novelty + 1e-6)

    severities: List[float] = []
    prev = None
    prev_domain = None
    for i, domain in enumerate(stream_domains):
        sev = _severity(z_arr[i], prev, feature_mean, feature_std, prev_domain is not None and prev_domain != domain)
        severities.append(sev)
        prev = z_arr[i]
        prev_domain = domain
    sev_arr = np.asarray(severities, dtype=np.float32)
    slope_arr = np.concatenate([[0.0], np.diff(sev_arr)]).astype(np.float32)

    degrade = []
    ref_window = int(os.environ.get('DA_OFFLINE_REF_WINDOW', '4'))
    for i, q in enumerate(q_arr):
        if i == 0:
            ref = float(q)
        else:
            ref = float(np.mean(q_arr[max(0, i - ref_window):i]))
        degrade.append(max(0.0, ref - float(q)))
    degrade_arr = np.asarray(degrade, dtype=np.float32)

    unc_proxy = 0.55 * (1.0 - z_arr[:, 7]) + 0.25 * z_arr[:, 6] + 0.20 * novelty
    unc_proxy = np.clip(unc_proxy, 0.0, 1.0).astype(np.float32)

    sev_x = []
    sev_y = []
    risk_x = []
    risk_y = []
    for i in range(len(stream_domains) - 1):
        sev_x.append([float(sev_arr[i]), float(slope_arr[i]), float(unc_proxy[i]), float(novelty[i])])
        sev_y.append(float(sev_arr[i + 1]))
        severity_plus = max(float(sev_arr[i]), float(sev_arr[i] + max(0.0, slope_arr[i])))
        risk_x.append([severity_plus, float(slope_arr[i]), float(unc_proxy[i]), float(novelty[i])])
        risk_y.append(float(degrade_arr[i + 1]))

    if len(risk_x) < 3:
        raise RuntimeError('not enough windows to fit offline prior; increase DA_OFFLINE_NUM_CYCLES or windows_per_domain')

    sev_model = GradientBoostingRegressor(random_state=1, n_estimators=160, max_depth=3).fit(np.asarray(sev_x, dtype=np.float32), np.asarray(sev_y, dtype=np.float32))
    risk_model = GradientBoostingRegressor(random_state=2, n_estimators=180, max_depth=3).fit(np.asarray(risk_x, dtype=np.float32), np.asarray(risk_y, dtype=np.float32))
    sev_res = np.asarray(sev_y, dtype=np.float32) - sev_model.predict(np.asarray(sev_x, dtype=np.float32))
    risk_res = np.asarray(risk_y, dtype=np.float32) - risk_model.predict(np.asarray(risk_x, dtype=np.float32))

    action_rho = {
        'A0': 0.00,
        'A1': 0.22,
        'A2': 0.46,
        'A3': 0.66,
    }
    component_priors = dict(DEFAULT_COMPONENT_PRIORS)
    # Make the priors reflect this stream's observed high-level drift: when stage
    # features move more than the head distribution, favor encoder updates.
    stage2_shift = float(np.mean(np.abs(np.diff(z_arr[:, [10, 12]], axis=0)))) if len(z_arr) > 1 else 0.0
    stage3_shift = float(np.mean(np.abs(np.diff(z_arr[:, [11, 13]], axis=0)))) if len(z_arr) > 1 else 0.0
    head_shift = float(np.mean(np.abs(np.diff(z_arr[:, [6, 7, 9]], axis=0)))) if len(z_arr) > 1 else 0.0
    total_shift = max(stage2_shift + stage3_shift + head_shift, 1e-6)
    component_priors['decode_head']['gain'] = float(0.030 + 0.050 * head_shift / total_shift)
    component_priors['encoder_stage3']['gain'] = float(0.035 + 0.070 * stage3_shift / total_shift)
    component_priors['encoder_stage2']['gain'] = float(0.030 + 0.060 * stage2_shift / total_shift)

    prior = {
        'version': 2,
        'source': 'cityscapes_stream_source_model',
        'source_ckpt': source_ckpt,
        'feature_names': FEATURE_NAMES,
        'sev_feature_names': ['severity_prev', 'drift_slope', 'uncertainty_prev', 'novelty_prev'],
        'risk_feature_names': ['severity_plus', 'drift_slope', 'uncertainty', 'novelty'],
        'severity_train_x': sev_x,
        'severity_train_y': sev_y,
        'risk_train_x': risk_x,
        'risk_train_y': risk_y,
        'severity_upper_bias': _safe_quantile(np.maximum(sev_res, 0.0).tolist(), 0.80, 0.02),
        'risk_upper_bias': _safe_quantile(np.maximum(risk_res, 0.0).tolist(), 0.80, 0.01),
        'aleatoric_base': _safe_quantile(np.abs(risk_res).tolist(), 0.70, 0.04),
        'tau_delta': max(_safe_quantile(degrade_arr.tolist(), 0.70, 0.06), 0.03),
        'tau_novelty': max(float(tau_novelty), 0.10),
        'lambda_novelty': float(os.environ.get('DA_PRIOR_LAMBDA_NOVELTY', '0.30')),
        'lambda_cost': float(os.environ.get('DA_PRIOR_LAMBDA_COST', '0.70')),
        'beta_uncertainty': float(os.environ.get('DA_PRIOR_BETA_UNCERTAINTY', '0.80')),
        'feature_mean': feature_mean.tolist(),
        'feature_std': feature_std.tolist(),
        'train_z': z_arr.tolist(),
        'component_priors': component_priors,
        'action_space': {k: dict(cfg.__dict__, rho=action_rho.get(k, cfg.rho)) for k, cfg in ACTION_SPACE.items()},
        'offline_config': {
            'num_cycles': num_cycles,
            'windows_per_domain': windows_per_domain,
            'train_samples_per_window': train_samples,
            'eval_samples_per_window': eval_samples,
            'repr_batches': repr_batches,
            'image_hw': [image_h, image_w],
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(prior, ensure_ascii=False, indent=2), encoding='utf-8')
    with metrics_out.open('w', newline='', encoding='utf-8') as f:
        fieldnames = list(rows[0].keys()) + ['severity', 'drift_slope', 'novelty', 'uncertainty_proxy', 'degradation'] + FEATURE_NAMES
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, row in enumerate(rows):
            out = dict(row)
            out.update({
                'severity': float(sev_arr[i]),
                'drift_slope': float(slope_arr[i]),
                'novelty': float(novelty[i]),
                'uncertainty_proxy': float(unc_proxy[i]),
                'degradation': float(degrade_arr[i]),
            })
            out.update({name: float(z_arr[i, j]) for j, name in enumerate(FEATURE_NAMES)})
            writer.writerow(out)
    print(json.dumps({
        'prior': str(out_path),
        'window_metrics': str(metrics_out),
        'num_windows': len(rows),
        'mean_source_miou': float(q_arr.mean()),
        'mean_degradation': float(degrade_arr.mean()),
        'tau_delta': prior['tau_delta'],
        'tau_novelty': prior['tau_novelty'],
        'component_priors': component_priors,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
