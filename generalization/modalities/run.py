#!/usr/bin/env python3
"""Replay four data modalities with the legacy adapter or a frozen source model.

DA uses confidence-filtered pseudo-labels. CL uses available target labels and
a bounded replay buffer.
"""
from __future__ import annotations

import argparse, csv, json, random, time
from collections import deque
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

DATA = Path("data/raw/generalization/modalities")


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def gas_domains(max_per_domain: int, seed: int, data_root: Path):
    def read_batch(path):
        rows, labels = [], []
        for line in path.read_text(encoding="utf-8").splitlines():
            fields = line.split(); labels.append(int(fields[0]) - 1)
            rows.append([float(item.split(":")[1]) for item in fields[1:]])
        return np.asarray(rows, np.float32), np.asarray(labels, np.int64)
    out = []
    for batch in range(1, 11):
        x, y = read_batch(data_root / "gas_sensor_array_drift" / f"batch{batch}.dat")
        out.append((f"B{batch}", subsample(x, y, max_per_domain, seed + batch)))
    return out[0], [("B2-3", join_domains(out[1:3], max_per_domain, seed)),
                    ("B4-6", join_domains(out[3:6], max_per_domain, seed + 1)),
                    ("B7-8", join_domains(out[6:8], max_per_domain, seed + 2)),
                    ("B9-10", join_domains(out[8:10], max_per_domain, seed + 3))]


def elec_domains(max_per_domain: int, seed: int, data_root: Path):
    df = pd.read_csv(data_root / "elec2.csv")
    x = df.drop(columns=["class"]).to_numpy(np.float32); y = df["class"].to_numpy(np.int64)
    cuts = np.linspace(0, len(df), 6, dtype=int)
    chunks = [subsample(x[cuts[i]:cuts[i+1]], y[cuts[i]:cuts[i+1]], max_per_domain, seed+i)
              for i in range(5)]
    return ("early", chunks[0]), [("early-middle", chunks[1]), ("middle", chunks[2]),
                                    ("late-middle", chunks[3]), ("late", chunks[4])]


def graph_domains(max_per_domain: int, seed: int, data_root: Path):
    graph_root = data_root / "tgb"
    candidates = sorted(graph_root.rglob("tgbl-review_edgelist_v2.csv"))
    if not candidates:
        raise FileNotFoundError(f"Missing tgbl-review_edgelist_v2.csv under {graph_root}")
    df = pd.read_csv(candidates[0])
    cuts = (np.asarray([0, .15, .40, .70, 1.0]) * len(df)).astype(int)
    rng = np.random.default_rng(seed)
    def make(part, name):
        # Temporal link prediction: observed edges are positives and one
        # same-time source/random-target edge is a negative for each positive.
        if len(part) > max_per_domain:
            part = part.iloc[rng.choice(len(part), max_per_domain, replace=False)].copy()
        nodes = df["target"].to_numpy()
        neg = rng.choice(nodes, len(part), replace=True)
        ts = part["ts"].to_numpy(np.float32)
        def feat(src, dst):
            src, dst = src.astype(np.float32), dst.astype(np.float32)
            return np.c_[np.log1p(src), np.log1p(dst), np.sin(src * .0001), np.cos(dst * .0001),
                           (ts - df.ts.min()) / max(float(df.ts.max() - df.ts.min()), 1.)].astype(np.float32)
        pos = feat(part.source.to_numpy(), part.target.to_numpy())
        negx = feat(part.source.to_numpy(), neg)
        return name, (np.r_[pos, negx], np.r_[np.ones(len(pos)), np.zeros(len(negx))].astype(np.int64))
    sections = [make(df.iloc[cuts[i]:cuts[i+1]], name) for i, name in enumerate(("early", "mid", "late", "recent"))]
    return sections[0], sections[1:]


def video_feature(path: Path, severity: float):
    cap = cv2.VideoCapture(str(path)); count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    ids = np.linspace(0, max(count - 1, 0), 4, dtype=int); feats = []
    for frame_id in ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_id)); ok, frame = cap.read()
        if not ok: continue
        frame = cv2.resize(frame, (96, 72))
        if severity:
            frame = cv2.GaussianBlur(frame, (0, 0), severity * 2.0)
            noise = np.random.default_rng(frame_id).normal(0, severity * 25, frame.shape)
            frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).ravel(); hist /= max(hist.sum(), 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        feats.append(np.r_[hist, gray.mean()/255., gray.std()/255.])
    cap.release()
    return np.mean(feats, axis=0) if feats else np.zeros(34, np.float32)


def video_domains(max_per_domain: int, seed: int, data_root: Path):
    root = data_root / "hmdb51" / "videos"; rng = np.random.default_rng(seed)
    source_x, source_y = [], []; targets = [([], []) for _ in range(3)]
    for label, cls in enumerate(sorted(p for p in root.iterdir() if p.is_dir())):
        videos = sorted(cls.glob("*.avi")); rng.shuffle(videos)
        n = min(len(videos), max(5, max_per_domain // 51)); source_n = max(1, int(.40*n))
        groups = [videos[:source_n], *np.array_split(videos[source_n:n], 3)]
        for p in groups[0]: source_x.append(video_feature(p, 0.0)); source_y.append(label)
        for i, group in enumerate(groups[1:]):
            for p in group: targets[i][0].append(video_feature(p, (.18, .42, .72)[i])); targets[i][1].append(label)
    if not source_y or any(len(labels) < 2 for _, labels in targets):
        raise ValueError(f"Expected extracted HMDB51 class folders with AVI files under {root}")
    source = (np.asarray(source_x, np.float32), np.asarray(source_y, np.int64))
    names = ("mild", "moderate", "severe")
    return ("original", source), [(names[i], (np.asarray(x, np.float32), np.asarray(y, np.int64))) for i,(x,y) in enumerate(targets)]


def subsample(x, y, count, seed):
    if len(y) <= count: return x, y
    rng = np.random.default_rng(seed); ind = rng.choice(len(y), count, replace=False); return x[ind], y[ind]

def join_domains(items, count, seed):
    return subsample(np.concatenate([v[1][0] for v in items]), np.concatenate([v[1][1] for v in items]), count, seed)

def load_stream(modality, max_per_domain, seed, data_root):
    return {"graph": graph_domains, "timeseries": gas_domains, "tabular": elec_domains, "video": video_domains}[modality](max_per_domain, seed, data_root)


class Net(torch.nn.Module):
    def __init__(self, dim, classes):
        super().__init__(); self.net = torch.nn.Sequential(torch.nn.Linear(dim, 128), torch.nn.ReLU(), torch.nn.Dropout(.1), torch.nn.Linear(128, classes))
    def forward(self, x): return self.net(x)

def tensors(x, y, device): return torch.tensor(x, device=device), torch.tensor(y, device=device)
def acc(model, x, y, device):
    model.eval()
    with torch.no_grad(): return float((model(torch.tensor(x, device=device)).argmax(1).cpu().numpy() == y).mean())

def mean_confidence(model, x, device):
    model.eval()
    with torch.no_grad(): return float(model(torch.tensor(x, device=device)).softmax(1).max(1).values.mean().cpu())

def fit_source(model, x, y, epochs, device, seed):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4); rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        for ind in np.array_split(rng.permutation(len(y)), max(1, len(y)//128)):
            xb, yb = tensors(x[ind], y[ind], device); loss = torch.nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()

def online(model, source, stream, setting, method, device, seed, guard_drop=.02):
    sx, sy = source; replay = deque(zip(sx, sy), maxlen=min(2000, len(sy))); rows = []; rng = np.random.default_rng(seed)
    anchor = {n:p.detach().clone() for n,p in model.named_parameters()}; opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    levels = {name: (i + 1) / (len(dict.fromkeys(name for name, _ in stream)) + 1) for i, name in enumerate(dict.fromkeys(name for name, _ in stream))}
    previous_domain = None
    for round_id, (name, (x, y)) in enumerate(stream):
        order = rng.permutation(len(y)); split = max(1, len(y)//2); adapt_i, eval_i = order[:split], order[split:]
        before = acc(model, x[eval_i], y[eval_i], device); confidence = mean_confidence(model, x[adapt_i], device)
        clear_before = acc(model, sx, sy, device); state = deepcopy(model.state_dict()); started = time.time()
        optimizer_state = deepcopy(opt.state_dict()) if method == "legacy-adapter" else None
        used = 0; loss_value = 0.
        if method == "legacy-adapter":
            model.train()
            for ind in np.array_split(adapt_i, max(1, len(adapt_i)//128)):
                xb = torch.tensor(x[ind], device=device); logits = model(xb); probs = logits.softmax(1); conf, pseudo = probs.max(1)
                if setting == "cl":
                    target_loss = torch.nn.functional.cross_entropy(logits, torch.tensor(y[ind], device=device)); used += len(ind)
                else:
                    keep = conf >= .70; target_loss = torch.nn.functional.cross_entropy(logits[keep], pseudo[keep]) if keep.any() else logits.sum()*0; used += int(keep.sum())
                ri = rng.choice(len(replay), min(128, len(replay)), replace=False); rx = np.asarray([replay[i][0] for i in ri]); ry = np.asarray([replay[i][1] for i in ri])
                replay_loss = torch.nn.functional.cross_entropy(model(torch.tensor(rx, device=device)), torch.tensor(ry, device=device))
                anchor_loss = sum((p-anchor[n]).pow(2).mean() for n,p in model.named_parameters())
                loss = target_loss + .5*replay_loss + 1e-5*anchor_loss; opt.zero_grad(); loss.backward(); opt.step(); loss_value += float(loss.detach())
        if setting == "cl":
            for i in adapt_i: replay.append((x[i], y[i]))
        after = acc(model, x[eval_i], y[eval_i], device); clear_after = acc(model, sx, sy, device)
        rollback = int(clear_after < clear_before - guard_drop)
        if rollback:
            model.load_state_dict(state)
            if optimizer_state is not None:
                opt.load_state_dict(optimizer_state)
            after = before
            clear_after = clear_before
        rows.append({"round":round_id,"target_domain":name,"feedback_domain":previous_domain,"setting":setting,"method":method,"action":"Legacy-adapter" if method=="legacy-adapter" else "Source-only","action_steps":max(1, len(adapt_i)//128) if method=="legacy-adapter" else 0,"severity":levels[name],"mean_confidence":confidence,"risk_score":levels[name] + .75*(1-confidence),"n_adapt":len(adapt_i),"n_eval":len(eval_i),"labels_used":len(adapt_i) if setting=="cl" and method=="legacy-adapter" else 0,"pseudo_labels_used":used if setting=="da" and method=="legacy-adapter" else 0,"before_acc":before,"after_acc":after,"delta_acc":after-before,"clear_before_acc":clear_before,"clear_after_acc":clear_after,"rollback":rollback,"adapt_loss":loss_value/max(1, len(adapt_i)//128),"retraining_time_s":time.time()-started})
        previous_domain = name
    return rows

def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--modality", choices=("graph","timeseries","tabular","video"), required=True)
    p.add_argument("--setting", choices=("da","cl"), default="da"); p.add_argument("--stage", choices=("pretrain","online","all"), default="all")
    p.add_argument("--method", choices=("source","legacy-adapter"), default="legacy-adapter"); p.add_argument("--result-root", type=Path, default=Path("results/generalization/modalities"))
    p.add_argument("--max-per-domain", type=int, default=12000); p.add_argument("--epochs", type=int, default=20); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--cycles", type=int, default=5, help="Repeat the ordered target-domain stream, matching the model-adaptation protocol.")
    p.add_argument("--windows-per-domain", type=int, default=2, help="Independent online windows per target domain in every cycle.")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Use cpu to avoid probing an incompatible CUDA driver.")
    p.add_argument("--data-root", type=Path, default=DATA)
    args=p.parse_args()
    if args.max_per_domain < 2 or min(args.epochs, args.cycles, args.windows_per_domain) < 1:
        p.error("Use at least two samples per domain and positive epoch and window counts")
    seed_everything(args.seed)
    device = torch.device("cpu" if args.device == "cpu" else ("cuda" if args.device == "cuda" else ("cuda" if torch.cuda.is_available() else "cpu")))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable.")
    out=args.result_root / args.modality / args.setting / args.method; out.mkdir(parents=True, exist_ok=True)
    (source_name, (sx,sy)), targets=load_stream(args.modality, args.max_per_domain, args.seed, args.data_root); scaler=StandardScaler().fit(sx); sx=scaler.transform(sx).astype(np.float32); targets=[(n,(scaler.transform(x).astype(np.float32),y)) for n,(x,y) in targets]
    classes=int(max([sy.max(), *[y.max() for _,(_,y) in targets]])+1); ckpt=out/"source_pretrained.pt"
    if any(len(y) < 2 for _, (_, y) in targets):
        raise ValueError("Each target domain needs samples for both adaptation and evaluation")
    stream=[item for _ in range(args.cycles) for item in targets for _ in range(args.windows_per_domain)]
    scenario={"modality":args.modality,"setting":args.setting,"source_domain":source_name,"target_domains":[n for n,_ in targets],"stream_protocol":f"{args.cycles} cycles x {len(targets)} ordered domains x {args.windows_per_domain} windows","rounds":len(stream),"source_samples":int(len(sy)),"target_samples":{n:int(len(y)) for n,(_,y) in targets},"target_labels_used_for_da":False,"seed":args.seed}
    (out/"scenario.json").write_text(json.dumps(scenario,indent=2),encoding="utf-8")
    if args.stage in ("pretrain","all"):
        model=Net(sx.shape[1],classes).to(device); fit_source(model,sx,sy,args.epochs,device,args.seed); torch.save({"state":model.state_dict(),"mean":scaler.mean_,"scale":scaler.scale_,"input_dim":sx.shape[1],"classes":classes,"scenario":scenario},ckpt)
        print(f"[pretrain] {ckpt} source_acc={acc(model,sx,sy,device):.4f}")
    if args.stage in ("online","all"):
        if not ckpt.exists(): raise FileNotFoundError(f"Missing {ckpt}; run --stage pretrain first.")
        state=torch.load(ckpt,map_location=device); model=Net(state["input_dim"],state["classes"]).to(device); model.load_state_dict(state["state"])
        rows=online(model,(sx,sy),stream,args.setting,args.method,device,args.seed+91); write_rows(out/"round_metrics.csv",rows)
        summary={**scenario,"method":args.method,"avg_before_acc":float(np.mean([r["before_acc"] for r in rows])),"avg_after_acc":float(np.mean([r["after_acc"] for r in rows])),"result_dir":str(out)}
        (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8"); print(json.dumps(summary,indent=2))

if __name__ == "__main__": main()
