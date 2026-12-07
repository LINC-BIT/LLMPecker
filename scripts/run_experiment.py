"""Run one LLMPecker workload or baseline from the checkout."""

import argparse
import os
from pathlib import Path
import sys


WORKLOADS = (
    "image_classification_da", "semantic_segmentation_da", "object_detection_da",
    "speech_recognition_da", "dialogue_generation_da", "multimodal_da",
    "image_classification_cl", "speech_recognition_cl", "multimodal_cl",
)
WORKLOAD_ALIASES = {"asr_da": "speech_recognition_da", "asr_cl": "speech_recognition_cl"}
METHODS = (
    "llmpecker", "source-only", "proceed", "pht", "mcd-dd", "ddg-da",
    "l2a", "adashift", "adashadow", "cotta", "mmd-uda", "risk-controller",
)
SCHEDULER_TASKS = {
    "image_classification": "image_classification",
    "semantic_segmentation": "semantic_segmentation",
    "speech_recognition": "asr",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("workload", choices=(*WORKLOADS, *WORKLOAD_ALIASES))
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--smoke", action="store_true", help="Use smaller samples and shorter streams.")
    args, extra = parser.parse_known_args()
    workload = WORKLOAD_ALIASES.get(args.workload, args.workload)
    application, setting = workload.rsplit("_", 1)

    repo_root = Path(__file__).resolve().parents[1]
    os.chdir(repo_root)
    if args.method == "llmpecker":
        scheduler_task = SCHEDULER_TASKS.get(application)
        if scheduler_task is None:
            parser.error(f"{workload} has no LLMPecker scheduler adapter")
        smoke = [
            "--samples", "4", "--batch-size", "2", "--block-limit", "1",
            "--period", "3", "--durations", "1", "--max-iterations", "1",
            "--replays", "2", "--epochs", "20", "--cycles", "2", "--tolerance", "1.0",
        ]
        if application == "semantic_segmentation":
            smoke.extend(["--image-size", "128", "256"])
        os.execv(sys.executable, [
            sys.executable, "-m", "llmpecker.run",
            "--setting", setting, "--task", scheduler_task,
            *(smoke if args.smoke else []), *extra,
        ])
        return

    if extra:
        parser.error("unrecognized arguments: " + " ".join(extra))
    method = args.method.replace("-", "_")
    module = f"baselines.{method}.{workload}"
    if not Path("baselines", method, workload + ".py").is_file():
        parser.error(f"{workload} has no {args.method} baseline")
    if args.smoke:
        settings = {
            "NUM_CYCLES": 1, "WINDOWS_PER_DOMAIN": 1, "NUM_WORKERS": 0,
            "BATCH_SIZE": 2, "TRAIN_SAMPLES_PER_WINDOW": 4, "EVAL_SAMPLES_PER_WINDOW": 4,
            "SOURCE_REPLAY_SAMPLES": 4, "SOURCE_REPLAY_BATCH": 2,
            "CLEAR_GUARD_SAMPLES": 4, "SOURCE_GUARD_SAMPLES": 4,
            "ITER_EVAL_SAMPLES": 4, "A1_STEPS": 1, "A2_STEPS": 1, "A3_STEPS": 1,
            "EVAL_GEN_BATCHES": 1, "TAG": "smoke-" + args.method,
        }
        for key, value in settings.items():
            os.environ[f"{setting.upper()}_{key}"] = str(value)
    os.execv(sys.executable, [sys.executable, "-m", module])


if __name__ == "__main__":
    main()
