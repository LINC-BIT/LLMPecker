"""
Offline pretraining for the PROCEED-style adapter on source images.

The source-pretrained ViT is kept frozen by default. We synthesize
image-level concept drifts with stochastic augmentations and train:
  concept drift -> layer-wise alpha/beta scaling coefficients.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from transformers import ViTConfig, ViTForImageClassification

from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.image_classification.proceed_support import (
    ProceedAdapter,
    ProceedConceptEncoder,
    apply_proceed_scales,
    clear_proceed_scales,
    forward_cls_and_probs,
    random_drift_augment_batch,
    wrap_vit_with_proceed,
)

set_random_seed(1)
torch.set_num_threads(4)


SOURCE_CKPT_DEFAULT = "checkpoints/image_classification/source_vit.pt"
ADAPTER_CKPT_DEFAULT = "checkpoints/image_classification/proceed_adapter.pt"
SOURCE_ROOT_DEFAULT = "data/raw/synsigns/train_ImageFolder/"


def _build_train_loader(root: str, batch_size: int, workers: int):
    tfm = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    ds = ImageFolder(root, transform=tfm)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True)
    return ds, loader


def _infinite_iterator(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def _load_source_model(ckpt_path: str, device: torch.device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Source pretrained checkpoint not found: {ckpt_path}\n"
            "Please run train_vit.py first."
        )
    state = torch.load(ckpt_path, map_location="cpu")
    num_labels = int(state.get("num_labels", 42))
    if os.environ.get("DA_LOAD_BACKBONE", "0") == "1":
        backbone = os.environ.get("DA_VIT_BACKBONE", "google/vit-base-patch16-224")
        try:
            model = ViTForImageClassification.from_pretrained(
                backbone,
                num_labels=num_labels,
                ignore_mismatched_sizes=True,
                local_files_only=True,
            )
        except Exception as e:
            logger.warning(f"failed to load backbone ({backbone}), fallback to random config: {e}")
            model = ViTForImageClassification(ViTConfig(num_labels=num_labels))
    else:
        model = ViTForImageClassification(ViTConfig(num_labels=num_labels))
    model.load_state_dict(state["model_state_dict"], strict=False)
    model.to(device)
    return model, num_labels


def main():
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_root = os.environ.get("DA_SOURCE_ROOT", SOURCE_ROOT_DEFAULT)
    source_ckpt = os.environ.get("DA_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)
    out_ckpt = os.environ.get("DA_PROCEED_CKPT_OUT", ADAPTER_CKPT_DEFAULT)
    batch_size = int(os.environ.get("DA_BATCH_SIZE", os.environ.get("DA_SOURCE_BATCH_SIZE", "64")))
    workers = int(os.environ.get("DA_NUM_WORKERS", os.environ.get("DA_SOURCE_NUM_WORKERS", "8")))
    num_steps = int(os.environ.get("DA_PROCEED_PRETRAIN_STEPS", "800"))
    lr = float(os.environ.get("DA_PROCEED_PRETRAIN_LR", "1e-4"))
    concept_dim = int(os.environ.get("DA_PROCEED_CONCEPT_DIM", "128"))
    encoder_hidden = int(os.environ.get("DA_PROCEED_ENCODER_HIDDEN", "256"))
    bottleneck = int(os.environ.get("DA_PROCEED_BOTTLENECK", "32"))
    last_n_blocks = int(os.environ.get("DA_PROCEED_LAST_N_BLOCKS", "2"))
    concept_batches = int(os.environ.get("DA_PROCEED_CONCEPT_BATCHES", "1"))
    lambda_id = float(os.environ.get("DA_PROCEED_LAMBDA_ID", "1e-3"))
    strength_min = float(os.environ.get("DA_PROCEED_AUG_STRENGTH_MIN", "0.10"))
    strength_max = float(os.environ.get("DA_PROCEED_AUG_STRENGTH_MAX", "0.95"))

    _ds, loader = _build_train_loader(source_root, batch_size=batch_size, workers=workers)
    iterator = _infinite_iterator(loader)

    model, num_labels = _load_source_model(source_ckpt, device=device)
    layer_specs, wrapped_layers = wrap_vit_with_proceed(model, last_n_blocks=last_n_blocks, include_classifier=True)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    input_dim = int(model.config.hidden_size) + int(num_labels)
    prev_encoder = ProceedConceptEncoder(input_dim=input_dim, concept_dim=concept_dim, hidden_dim=encoder_hidden).to(device)
    curr_encoder = ProceedConceptEncoder(input_dim=input_dim, concept_dim=concept_dim, hidden_dim=encoder_hidden).to(device)
    adapter = ProceedAdapter(layer_specs=layer_specs, concept_dim=concept_dim, bottleneck_dim=bottleneck).to(device)
    opt = torch.optim.AdamW(
        list(prev_encoder.parameters()) + list(curr_encoder.parameters()) + list(adapter.parameters()),
        lr=lr,
    )

    history = []
    best = float("inf")
    for step in range(1, num_steps + 1):
        x, y = next(iterator)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        prev_strength = random.uniform(strength_min * 0.5, max(strength_min, strength_max - 0.15))
        curr_strength = random.uniform(max(prev_strength, strength_min), strength_max)
        x_prev = random_drift_augment_batch(x, strength=prev_strength)
        x_curr = random_drift_augment_batch(x, strength=curr_strength)

        with torch.no_grad():
            prev_cls, prev_probs = forward_cls_and_probs(model, x_prev)
            curr_cls, curr_probs = forward_cls_and_probs(model, x_curr)

        c_prev = prev_encoder(torch.cat([prev_cls, prev_probs], dim=1)).mean(dim=0)
        c_curr = curr_encoder(torch.cat([curr_cls, curr_probs], dim=1)).mean(dim=0)
        delta = c_curr - c_prev

        scales = adapter.generate_scales(delta)
        apply_proceed_scales(wrapped_layers, scales)
        logits = model(x_curr).logits
        clear_proceed_scales(model)

        loss_ce = F.cross_entropy(logits, y)
        loss_id = adapter.identity_penalty(device=device)
        loss = loss_ce + lambda_id * loss_id
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        with torch.no_grad():
            pred = logits.argmax(dim=1)
            acc = float((pred == y).float().mean().item())
            delta_norm = float(delta.norm().item())
        row = {
            "step": int(step),
            "loss_total": float(loss.detach().item()),
            "loss_ce": float(loss_ce.detach().item()),
            "loss_id": float(loss_id.detach().item()),
            "acc": acc,
            "delta_norm": delta_norm,
            "prev_strength": float(prev_strength),
            "curr_strength": float(curr_strength),
        }
        history.append(row)
        if step % 50 == 0 or step == 1 or step == num_steps:
            logger.info(
                f"[proceed-pretrain] step={step}/{num_steps} "
                f"loss={row['loss_total']:.4f} acc={acc:.4f} delta={delta_norm:.4f}"
            )
        if loss.detach().item() < best:
            best = float(loss.detach().item())
            Path(out_ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "prev_encoder": prev_encoder.state_dict(),
                    "curr_encoder": curr_encoder.state_dict(),
                    "adapter": adapter.state_dict(),
                    "config": {
                        "source_ckpt": source_ckpt,
                        "num_labels": int(num_labels),
                        "input_dim": int(input_dim),
                        "concept_dim": int(concept_dim),
                        "encoder_hidden": int(encoder_hidden),
                        "bottleneck": int(bottleneck),
                        "last_n_blocks": int(last_n_blocks),
                        "concept_batches": int(concept_batches),
                        "layer_specs": [
                            {
                                "key": spec.key,
                                "path": spec.path,
                                "in_features": int(spec.in_features),
                                "out_features": int(spec.out_features),
                            }
                            for spec in layer_specs
                        ],
                    },
                    "history_tail": history[-20:],
                },
                out_ckpt,
            )

    summary = {
        "adapter_checkpoint": out_ckpt,
        "num_steps": int(num_steps),
        "best_loss": float(best),
        "last_loss": float(history[-1]["loss_total"]) if history else None,
        "last_acc": float(history[-1]["acc"]) if history else None,
    }
    Path(out_ckpt).with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
