#!/usr/bin/env python3
"""Download BERT-base and RoBERTa-base once into this experiment's local models directory."""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPOS = {"bert": "bert-base-uncased", "roberta": "roberta-base"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architectures", nargs="+", choices=sorted(REPOS), default=sorted(REPOS))
    parser.add_argument("--output", default="checkpoints/backbones")
    args = parser.parse_args()
    output = Path(args.output)
    for architecture in args.architectures:
        repo = REPOS[architecture]
        destination = output / repo
        print(f"Downloading {repo} -> {destination}")
        snapshot_download(repo_id=repo, local_dir=str(destination), local_dir_use_symlinks=False)
        print(f"Ready: {destination}")


if __name__ == "__main__":
    main()
