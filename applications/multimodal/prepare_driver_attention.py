#!/usr/bin/env python3
import argparse
import json
import os
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from applications.object_detection.bdd100k import load_manifest
from utils.paths import manifest_reference


LABEL_MAP = {
    2: "vulnerable road user",
    3: "car",
    4: "truck",
    5: "bus",
    6: "other large vehicle",
    9: "traffic light",
    10: "traffic sign",
}

VEHICLE_LABELS = {3, 4, 5, 6}
VRU_LABELS = {2}
SIGNAL_LABELS = {9, 10}


def _traffic_level(vehicle_count: int) -> str:
    if vehicle_count >= 10:
        return "dense traffic"
    if vehicle_count >= 5:
        return "moderate traffic"
    return "light traffic"


def _attention_level(score: int) -> Tuple[str, int]:
    if score >= 5:
        return "high attention", 2
    if score >= 3:
        return "medium attention", 1
    return "low attention", 0


def _build_explanation(domain: str, weather: str, counts: Counter) -> Tuple[str, str, int, Dict]:
    vehicle_count = sum(counts[k] for k in VEHICLE_LABELS)
    vru_count = sum(counts[k] for k in VRU_LABELS)
    signal_count = sum(counts[k] for k in SIGNAL_LABELS)
    heavy_count = counts[4] + counts[5] + counts[6]

    score = 0
    reasons = []

    if domain == "night":
        score += 2
        reasons.append("visibility is reduced at night")
    elif weather == "cloudy":
        score += 1
        reasons.append("the scene has lower illumination than a clear daytime road")

    if domain in {"rain", "snow"} or weather in {"rainy", "snowy"}:
        score += 2
        reasons.append("weather conditions can reduce road visibility and traction")

    if vru_count > 0:
        score += 2
        reasons.append("vulnerable road users appear in or near the driving path")

    if heavy_count > 0:
        score += 1
        reasons.append("large vehicles increase interaction complexity")

    if vehicle_count >= 10:
        score += 2
        reasons.append("traffic is dense")
    elif vehicle_count >= 5:
        score += 1
        reasons.append("multiple surrounding vehicles require monitoring")

    if signal_count >= 4:
        score += 1
        reasons.append("many traffic control elements need attention")

    answer, label = _attention_level(score)

    scene_bits = []
    if vehicle_count:
        scene_bits.append(f"{vehicle_count} vehicles")
    if vru_count:
        scene_bits.append(f"{vru_count} vulnerable road users")
    if counts[9]:
        scene_bits.append(f"{counts[9]} traffic lights")
    if counts[10]:
        scene_bits.append(f"{counts[10]} traffic signs")
    if not scene_bits:
        scene_bits.append("few salient road objects")

    traffic_level = _traffic_level(vehicle_count)
    weather_word = weather if weather else domain
    if weather_word == "clear" and domain == "daytime":
        prefix = "This is a clear daytime driving scene"
    else:
        prefix = f"This is a {domain} driving scene under {weather_word} conditions"

    explanation = prefix + f" with {traffic_level} and " + ", ".join(scene_bits) + ". "
    if reasons:
        explanation += "Driver attention should increase because " + "; ".join(reasons) + "."
    else:
        explanation += "The scene appears relatively stable and requires only routine monitoring."

    scene_summary = f"{domain} / {weather_word}; {traffic_level}; " + ", ".join(scene_bits)
    aux = {
        "vehicle_count": vehicle_count,
        "vru_count": vru_count,
        "signal_count": signal_count,
        "heavy_vehicle_count": heavy_count,
        "traffic_level": traffic_level,
        "risk_score": score,
    }
    return answer, explanation, label, aux


def _convert_record(item: dict, split_name: str) -> Dict:
    counts = Counter(item["labels"])
    answer, explanation, label, aux = _build_explanation(item["domain"], item.get("weather", ""), counts)
    object_counts = {LABEL_MAP[k]: int(v) for k, v in counts.items() if k in LABEL_MAP}
    return {
        "image": item["image"],
        "name": item["name"],
        "split": split_name,
        "domain": item["domain"],
        "timeofday": item.get("timeofday", item["domain"]),
        "weather": item.get("weather", ""),
        "question": "What level of driver attention is required in this scene?",
        "answer": answer,
        "label": label,
        "label_text": answer,
        "explanation": explanation,
        "scene_summary": f"{item['domain']} scene with {aux['traffic_level']}",
        "object_counts": object_counts,
        "num_boxes": len(item["boxes"]),
        "task": "driver_attention_understanding_proxy",
        **aux,
    }


def _write_jsonl(path: str, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            reference = manifest_reference(row["image"], path)
            f.write(json.dumps(dict(row, image=reference), ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bdd-root",
        default="data/streams/bdd100k",
    )
    parser.add_argument(
        "--out-root",
        default="data/streams/driver_attention",
    )
    args = parser.parse_args()

    os.makedirs(args.out_root, exist_ok=True)

    train_manifest = load_manifest(os.path.join(args.bdd_root, "manifests", "train_manifest.json"))
    val_manifest = load_manifest(os.path.join(args.bdd_root, "manifests", "val_manifest.json"))

    source_train = [_convert_record(x, "source_train") for x in train_manifest if x["domain"] == "daytime"]
    source_val = [_convert_record(x, "source_val") for x in val_manifest if x["domain"] == "daytime"]
    domain_rows = defaultdict(list)
    for item in val_manifest:
        if item["domain"] != "daytime":
            domain_rows[item["domain"]].append(_convert_record(item, item["domain"]))

    _write_jsonl(os.path.join(args.out_root, "source_train.jsonl"), source_train)
    _write_jsonl(os.path.join(args.out_root, "source_val.jsonl"), source_val)
    all_rows = []
    for domain in ["cloudy", "rain", "snow", "night"]:
        rows = domain_rows.get(domain, [])
        _write_jsonl(os.path.join(args.out_root, f"{domain}.jsonl"), rows)
        all_rows.extend(rows)

    all_rows = source_train + source_val + all_rows
    _write_jsonl(os.path.join(args.out_root, "all_records.jsonl"), all_rows)

    stats = {
        "source_train": len(source_train),
        "source_val": len(source_val),
        "domains": {k: len(v) for k, v in domain_rows.items()},
        "label_distribution": {},
    }
    label_ctr = Counter(row["label_text"] for row in all_rows)
    stats["label_distribution"] = dict(label_ctr)
    with open(os.path.join(args.out_root, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    readme = """# BDD-A Proxy Dataset

This directory contains a derived BDD-A style proxy dataset built from the
existing BDD100K DA data under:

data/streams/bdd100k

It is not the official BDD-A release. Instead, it reuses BDD100K images and
detection annotations to construct a lightweight multimodal driver-attention
understanding task with:

- image
- question
- attention label
- short explanation

Files:

- source_train.jsonl: source-domain daytime training records
- source_val.jsonl: source-domain daytime validation records
- cloudy.jsonl / rain.jsonl / snow.jsonl / night.jsonl: target drift streams
- all_records.jsonl: concatenation of all records
- stats.json: record counts and label statistics
"""
    with open(os.path.join(args.out_root, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
