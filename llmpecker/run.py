"""Profile ViT on separate historical streams and replay the online scheduler."""

import argparse
from collections import defaultdict
import csv
from functools import partial
from itertools import combinations, product
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from applications.image_classification.class_incremental_data import DEFAULT_TASK_ORDER, load_source_model
from llmpecker.predictor import (
    AccuracyPredictor, calibration, combined_uncertainty, rows_for, uncertainty_components,
)
from llmpecker.scheduler import BlockProfiles, Window, longest_reliable_period, search
from llmpecker.vision import ViTWorkload, prepare_batches, windows


DOMAINS = {"da": ("clear", "fog", "rain", "night"), "cl": tuple(DEFAULT_TASK_ORDER)}
STREAM = Path("data/streams/gtsrb")
SOURCE = Path("checkpoints/image_classification/source_vit.pt")
SEG_STREAM = Path("data/streams/cityscapes")
SEG_CHECKPOINT = Path("checkpoints/semantic_segmentation/source_segformer_b2.pt")


def accuracy_curve(workload, batches, scaled=False):
    return np.asarray([workload.accuracy(batch, scaled)[0] for batch in batches])


def replay(args, workload, phase, replay_id, profile_bank):
    period = args.period
    domains = args.domains
    if phase == "validation":
        domains = domains[::-1]
    sequence = [domains[(i + replay_id) % len(domains)] for i in range(period)]
    batches = args.prepare_batches(args.stream, sequence, args.samples, args.batch_size,
                              args.seed + 29 * replay_id, phase, args.setting, workload.device)
    train = [batches(tick, 0, args.setting == "cl") for tick in range(period)]
    evaluate = [batches(tick, 1) for tick in range(period)]
    old = accuracy_curve(workload, evaluate)
    scaled = []
    for batch in evaluate:
        acc, latency = workload.accuracy(batch, scaled=True, measure=True)
        scaled.append(acc)
        profile_bank["latency"].append(latency)
    features = workload.observe(train[0], replay_id, 0.0)
    rows = rows_for(features, range(period), Window(0, 0))
    targets = [[old[i], scaled[i], np.nan] for i in range(period)]
    base = {k: v.detach().cpu().clone() for k, v in workload.model.state_dict().items()}
    full_step_seconds, _ = workload.retrain(train[0], None, args.max_iterations)
    workload.model.load_state_dict(base)
    for window in windows(period, args.durations):
        steps = min(args.max_iterations, int(window.duration * args.tick_seconds / full_step_seconds))
        if steps:
            workload.retrain(train[window.start], None, steps)
        future = accuracy_curve(workload, evaluate[window.end:])
        updated = [np.nan] * window.end + future.tolist()
        rows.extend(rows_for(features, range(period), window))
        targets.extend([old[i], scaled[i], updated[i]] for i in range(period))
        workload.model.load_state_dict(base)
    if phase == "history":
        def record_full(iteration):
            profile_bank["full"][iteration].append(accuracy_curve(workload, evaluate) - old)

        workload.retrain(train[0], None, args.max_iterations, record_full)
        workload.model.load_state_dict(base)
        collect_profiles(args, workload, train[0], evaluate, old, profile_bank)
    return rows, targets


def collect_profiles(args, workload, train, evaluate, old, bank):
    base = workload.snapshot()
    snapshots, deltas = {}, {}
    for block in workload.blocks:
        def record(iteration):
            snapshots[block, iteration] = workload.snapshot([block])
            previous = deltas.get((block, iteration - 1), np.zeros_like(old))
            current = accuracy_curve(workload, evaluate) - old
            deltas[block, iteration] = current
            bank["marginal"][block, iteration].append(current - previous)

        duration, memory = workload.retrain(train, [block], args.max_iterations, record, measure=True)
        bank["duration"][block].append(duration)
        bank["memory"][block].append(memory)
        workload.restore(base)
    for left, right in combinations(workload.blocks, 2):
        for i, j in product(range(1, args.max_iterations + 1), repeat=2):
            workload.restore(snapshots[left, i])
            workload.restore(snapshots[right, j])
            joint = accuracy_curve(workload, evaluate) - old
            bank["pair"][left, right, i, j].append(joint - deltas[left, i] - deltas[right, j])
            workload.restore({left: base[left], right: base[right]})


def fit(args, workload):
    bank = {key: defaultdict(list) for key in ("marginal", "duration", "memory", "pair", "full")}
    bank["latency"] = []
    rows, targets = [], []
    for replay_id in range(args.replays):
        x, y = replay(args, workload, "history", replay_id, bank)
        rows.extend(x)
        targets.extend(y)
        print(f"historical replay {replay_id + 1}/{args.replays}", flush=True)
    predictor = AccuracyPredictor(len(rows[0]) - 3, args.period, bounded_below=args.task != "asr")
    predictor.fit(rows, targets, args.epochs)
    workload.reference = None
    workload.last_severity = None
    val_rows, val_targets, val_ids = [], [], []
    for replay_id in range(args.replays):
        x, y = replay(args, workload, "validation", replay_id, bank)
        val_rows.extend(x)
        val_targets.extend(y)
        val_ids.extend([replay_id] * len(x))
        print(f"validation replay {replay_id + 1}/{args.replays}", flush=True)
    cal = calibration(predictor, (val_rows, val_ids), val_targets, args.tolerance)
    profiles = {}
    for block in workload.blocks:
        profiles[block] = []
        for iteration in range(1, args.max_iterations + 1):
            full = np.mean(bank["full"][iteration], axis=0)
            direct = np.mean(bank["marginal"][block, iteration], axis=0)
            ratio = [float(n / d) if abs(d) >= args.min_full_gain else None
                     for n, d in zip(direct, full)]
            profiles[block].append({"ratio": ratio, "direct": direct.tolist()})
    args.profile.parent.mkdir(parents=True, exist_ok=True)
    policy = {
        "setting": args.setting, "task": args.task, "image_size": args.image_size, "period": args.period, "tick_seconds": args.tick_seconds,
        "durations": args.durations, "scaled_layers": args.scaled_layers,
        "batch_size": args.batch_size, "samples": args.samples, "lr": args.lr, "feature_count": len(rows[0]) - 3,
        "blocks": profiles, "pairs": [[list(key), np.mean(values, axis=0).tolist()]
                                     for key, values in bank["pair"].items()],
        "latency_s": max(bank["latency"]),
        "memory_mb": {key: max(values) for key, values in bank["memory"].items()},
        "iterations_per_tick": {key: args.tick_seconds / max(values)
                                for key, values in bank["duration"].items()},
        "calibration": cal, "predictor": predictor.state_dict(),
    }
    temporary = args.profile.with_suffix(args.profile.suffix + ".tmp")
    torch.save(policy, temporary)
    temporary.replace(args.profile)
    print(json.dumps(cal))


def plan(features, predictor, policy, profiles, args, available_period):
    period = min(available_period, policy["period"])
    empty = Window(0, 0)
    options = windows(period, policy["durations"])
    rows = [row for window in (empty,) + options for row in rows_for(features, range(period), window)]
    mean, aleatoric, epistemic = uncertainty_components(predictor, rows)
    values = mean.reshape(-1, period, 3)
    uncertainty = combined_uncertainty(aleatoric, epistemic, policy["calibration"]).reshape(-1, period, 3)
    relevant = np.zeros_like(uncertainty, dtype=bool)
    relevant[0, :, :2] = True
    for i, window in enumerate(options, 1):
        relevant[i, window.end:, 2] = True
    estimate = np.max(np.where(relevant, uncertainty, 0.0), axis=(0, 2))
    h = longest_reliable_period(estimate, policy["calibration"]["threshold"], range(1, period + 1))
    if not h:
        return 0, 0.0, ()
    old, scaled = values[0, :h, 0], values[0, :h, 1]
    candidates = {block: [] for block in profiles.blocks}
    for i, window in enumerate(options, 1):
        if window.end >= h:
            continue
        full_gain = values[i, :h, 2] - old
        for block in candidates:
            update = profiles.update(block, window, full_gain)
            if update is not None:
                candidates[block].append(update)
    score, schedule = search(candidates, profiles, old, scaled, np.full(h, policy["latency_s"]),
                             args.memory_mb, args.latency_s, args.beam_width)
    return h, score, schedule


def online(args, workload):
    policy = torch.load(args.profile, map_location="cpu")
    expected = (args.setting, args.task, args.image_size, args.samples, args.batch_size, args.scaled_layers, args.lr, list(workload.blocks))
    actual = (policy["setting"], policy["task"], policy["image_size"], policy["samples"], policy["batch_size"],
              policy["scaled_layers"], policy["lr"], list(policy["blocks"]))
    if expected != actual:
        raise ValueError("Run with the same setting, batch/sample sizes, scaling, learning rate and blocks used for profiling")
    if args.tick_seconds != policy["tick_seconds"]:
        raise ValueError("Run with the same tick duration used for profiling")
    predictor = AccuracyPredictor(policy["feature_count"], policy["period"], bounded_below=args.task != "asr")
    predictor.load_state_dict(policy["predictor"])
    blocks = policy["blocks"]
    # One fixed retraining allocation consumes the entire available retraining
    # compute slice. The executor therefore has at most one active update.
    profiles = BlockProfiles(blocks, {tuple(key): values for key, values in policy["pairs"]},
                             policy["memory_mb"], policy["iterations_per_tick"],
                             dict.fromkeys(blocks, 1.0))
    domains = list(args.domains) * args.cycles
    batches = args.prepare_batches(args.stream, domains, args.samples, args.batch_size,
                              args.seed + 2000, "online", args.setting, workload.device)
    pending, snapshots, start, release = (), {}, 0, 0
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["tick", "domain", "accuracy", "prediction_period",
                                                  "predicted_gain", "schedule", "decision_s",
                                                  "retraining_s", "scaled", "deployed"])
        writer.writeheader()
        for tick, domain in enumerate(domains):
            deployed = bool(pending and tick == release)
            if deployed:
                workload.restore(snapshots)
                pending, snapshots = (), {}
            train = batches(tick, 0, args.setting == "cl")
            # The local replay assigns a fixed retraining compute slice. The
            # observed occupancy of that slice is either idle or active.
            active = any(w.window.start <= tick - start < w.window.end for w in pending)
            features = workload.observe(train, tick, float(active))
            h, score, decision, scheduled = 0, 0.0, 0.0, []
            if not pending and not args.no_retraining:
                decision_start = time.perf_counter()
                h, score, pending = plan(features, predictor, policy, profiles, args, len(domains) - tick)
                decision = time.perf_counter() - decision_start
                if pending:
                    start = tick
                    release = tick + max(update.window.end for update in pending)
                    scheduled = [[update.block, tick + update.window.start, update.window.duration,
                                  update.iterations] for update in pending]
            active = any(w.window.start <= tick - start < w.window.end for w in pending)
            accuracy, _ = workload.accuracy(batches(tick, 1), scaled=active)
            retraining = 0.0
            for update in pending:
                if tick == start + update.window.start:
                    state = workload.snapshot([update.block])
                    update_start = time.perf_counter()
                    try:
                        workload.retrain(train, [update.block], update.iterations)
                        snapshots.update(workload.snapshot([update.block]))
                    finally:
                        workload.restore(state)
                    retraining = time.perf_counter() - update_start
            if args.setting == "cl" and not active and not args.no_retraining:
                predictor.update_from_residual(features, accuracy)
            row = dict(tick=tick, domain=domain, accuracy=accuracy, prediction_period=h,
                       predicted_gain=score * args.tick_seconds, schedule=json.dumps(scheduled),
                       decision_s=decision, retraining_s=retraining, scaled=active, deployed=deployed)
            writer.writerow(row)
            file.flush()
            print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["profile", "run"])
    parser.add_argument("--setting", choices=DOMAINS, default="da")
    parser.add_argument("--task", choices=["image_classification", "semantic_segmentation", "asr"], default="image_classification")
    parser.add_argument("--stream", type=Path)
    parser.add_argument("--segformer-dir", default="checkpoints/backbones/segformer_b2")
    parser.add_argument("--image-size", nargs=2, type=int, default=[512, 1024])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--period", type=int, default=5)
    parser.add_argument("--durations", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--tick-seconds", type=float, default=10.0)
    parser.add_argument("--beam-width", type=int, default=16)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--scaled-layers", type=int, help="Number of encoder blocks used during retraining")
    parser.add_argument("--block-limit", type=int, default=0, help="Profile only the last N encoder blocks plus the head")
    parser.add_argument("--max-iterations", type=int, default=2)
    parser.add_argument("--replays", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--tolerance", type=float, default=0.20)
    parser.add_argument("--min-full-gain", type=float, default=0.01)
    parser.add_argument("--memory-mb", type=float, default=10_000)
    parser.add_argument("--latency-s", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-retraining", action="store_true")
    args = parser.parse_args()
    args.durations = sorted(set(args.durations))
    if args.scaled_layers is None:
        args.scaled_layers = 15 if args.task == "asr" else 8
    if (min(args.durations) < 1 or max(args.durations) >= args.period or args.replays < 2
            or min(args.max_iterations, args.batch_size, args.samples, args.epochs, args.cycles) < 1
            or args.tick_seconds <= 0 or args.min_full_gain <= 0 or args.block_limit < 0):
        parser.error("Require positive counts and tick duration, at least two replays, and 0 < duration < period")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    application = "speech_recognition" if args.task == "asr" else args.task
    workload_name = f"{application}_{args.setting}"
    args.profile = args.profile or Path("checkpoints/llmpecker") / (workload_name + ".pt")
    args.output = args.output or Path("results") / workload_name / "llmpecker"
    device = torch.device(args.device)
    args.domains = DOMAINS[args.setting]
    if args.task == "semantic_segmentation":
        if args.setting != "da":
            parser.error("Semantic segmentation uses the DA setting")
        from llmpecker.segmentation import SegFormerWorkload, prepare_segmentation
        from baselines.risk_controller.semantic_segmentation_da import _load_source_model

        args.stream = args.stream or SEG_STREAM
        args.checkpoint = args.checkpoint or SEG_CHECKPOINT
        args.prepare_batches = partial(prepare_segmentation, image_size=tuple(args.image_size))
        model = _load_source_model(str(args.checkpoint), args.segformer_dir, device)
        workload = SegFormerWorkload(model, device, args.block_limit, args.scaled_layers, args.lr)
    elif args.task == "asr":
        from applications.speech_recognition.continual_speech import load_source_model as load_conformer, stabilize_cuda
        from applications.speech_recognition.audio_data import SOURCE_CKPT_DEFAULT, STREAM_ROOT_DEFAULT
        from llmpecker.speech import ConformerWorkload, DOMAINS as SPEECH_DOMAINS, prepare_speech

        args.domains = SPEECH_DOMAINS
        args.stream = args.stream or Path(STREAM_ROOT_DEFAULT)
        args.checkpoint = args.checkpoint or Path(SOURCE_CKPT_DEFAULT)
        args.prepare_batches = prepare_speech
        stabilize_cuda()
        model = load_conformer(str(args.checkpoint), device)
        workload = ConformerWorkload(model, device, args.setting, args.block_limit, args.scaled_layers, args.lr)
    else:
        args.stream = args.stream or STREAM
        args.checkpoint = args.checkpoint or SOURCE
        args.prepare_batches = prepare_batches
        model = load_source_model(str(args.checkpoint), device)
        workload = ViTWorkload(model, device, args.setting, args.block_limit, args.scaled_layers, args.lr)
    (fit if args.command == "profile" else online)(args, workload)


if __name__ == "__main__":
    main()
