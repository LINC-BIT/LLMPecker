"""
Offline DDG-DA pretraining for image-classification domain adaptation.

The source-pretrained ViT stays frozen. We train:
1) a representation encoder that summarizes drifted windows,
2) a DDG generator that predicts sample-resampling weights and future drift strength.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from transformers import ViTConfig, ViTForImageClassification

from applications.image_classification.ddg_da_support import (
    DDGGenerator,
    DDGRepresentationEncoder,
    apply_ridge_classifier,
    random_drift_augment_batch,
    sample_strength_trajectory,
    weight_entropy,
    weighted_ridge_classifier,
)


SOURCE_CKPT_DEFAULT = "checkpoints/image_classification/source_vit.pt"
DDG_CKPT_DEFAULT = "checkpoints/image_classification/ddg_da.pt"
SOURCE_ROOT_DEFAULT = "data/raw/synsigns/train_ImageFolder/"


def _build_tfms():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


def _sample_subset(dataset, n: int, seed: int):
    if n <= 0 or n >= len(dataset):
        return dataset
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(dataset), size=n, replace=False).tolist()
    return Subset(dataset, idx)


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
        except Exception:
            model = ViTForImageClassification(ViTConfig(num_labels=num_labels))
    else:
        model = ViTForImageClassification(ViTConfig(num_labels=num_labels))
    model.load_state_dict(state["model_state_dict"], strict=False)
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, num_labels


def _forward_repr(
    source_model: ViTForImageClassification,
    encoder: DDGRepresentationEncoder,
    x: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        vit_out = source_model.vit(pixel_values=x)
        cls = vit_out.last_hidden_state[:, 0, :]
        logits = source_model.classifier(cls)
        probs = torch.softmax(logits, dim=1)
    return encoder(torch.cat([cls, probs], dim=1))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_root = os.environ.get("DA_SOURCE_ROOT", SOURCE_ROOT_DEFAULT)
    source_ckpt = os.environ.get("DA_SOURCE_CKPT", SOURCE_CKPT_DEFAULT)
    out_ckpt = os.environ.get("DA_DDG_CKPT_OUT", DDG_CKPT_DEFAULT)
    steps = int(os.environ.get("DA_DDG_PRETRAIN_STEPS", "800"))
    bs = int(os.environ.get("DA_BATCH_SIZE", "64"))
    workers = int(os.environ.get("DA_NUM_WORKERS", "8"))
    lr = float(os.environ.get("DA_DDG_PRETRAIN_LR", "1e-4"))
    max_samples = int(os.environ.get("DA_DDG_PRETRAIN_SAMPLES", "0"))
    history_windows = int(os.environ.get("DA_DDG_HISTORY_WINDOWS", "3"))
    concept_dim = int(os.environ.get("DA_DDG_CONCEPT_DIM", "128"))
    encoder_hidden = int(os.environ.get("DA_DDG_ENCODER_HIDDEN", "256"))
    context_hidden = int(os.environ.get("DA_DDG_CONTEXT_HIDDEN", "256"))
    sample_hidden = int(os.environ.get("DA_DDG_SAMPLE_HIDDEN", "128"))
    ridge = float(os.environ.get("DA_DDG_RIDGE", "1e-2"))
    lambda_strength = float(os.environ.get("DA_DDG_STRENGTH_LAMBDA", "0.5"))
    lambda_entropy = float(os.environ.get("DA_DDG_ENTROPY_LAMBDA", "1e-3"))
    log_every = int(os.environ.get("DA_DDG_LOG_EVERY", "50"))

    source_model, num_labels = _load_source_model(source_ckpt, device=device)
    ds = ImageFolder(source_root, transform=_build_tfms())
    ds = _sample_subset(ds, n=max_samples, seed=17)
    loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True)
    iterator = _infinite_iterator(loader)

    repr_input_dim = int(source_model.classifier.in_features) + num_labels
    encoder = DDGRepresentationEncoder(
        input_dim=repr_input_dim,
        concept_dim=concept_dim,
        hidden_dim=encoder_hidden,
    ).to(device)
    generator = DDGGenerator(
        history_windows=history_windows,
        concept_dim=concept_dim,
        context_hidden=context_hidden,
        sample_hidden=sample_hidden,
    ).to(device)
    opt = torch.optim.AdamW(list(encoder.parameters()) + list(generator.parameters()), lr=lr)

    best_loss = float("inf")
    records = []

    for step in range(1, steps + 1):
        x_hist, _y_hist = next(iterator)
        x_pool, y_pool = next(iterator)
        x_future, y_future = next(iterator)
        x_hist = x_hist.to(device, non_blocking=True)
        x_pool = x_pool.to(device, non_blocking=True)
        y_pool = y_pool.to(device, non_blocking=True)
        x_future = x_future.to(device, non_blocking=True)
        y_future = y_future.to(device, non_blocking=True)

        hist_strengths, future_strength = sample_strength_trajectory(history_windows=history_windows, device=device)
        history_concepts = []
        for strength in hist_strengths:
            x_hist_aug = random_drift_augment_batch(x_hist, float(strength.item()))
            hist_repr = _forward_repr(source_model, encoder, x_hist_aug)
            history_concepts.append(F.normalize(hist_repr.mean(dim=0), dim=0))
        history_concepts = torch.stack(history_concepts, dim=0)

        pool_repr = _forward_repr(source_model, encoder, x_pool)
        weights, pred_strength, _logits, _sims = generator(history_concepts, pool_repr)

        x_pool_pred = random_drift_augment_batch(x_pool, float(pred_strength.detach().item()))
        pool_repr_pred = _forward_repr(source_model, encoder, x_pool_pred)
        beta = weighted_ridge_classifier(
            x=pool_repr_pred,
            y=y_pool,
            weights=weights,
            num_classes=num_labels,
            reg=ridge,
        )

        x_future_true = random_drift_augment_batch(x_future, float(future_strength.item()))
        future_repr = _forward_repr(source_model, encoder, x_future_true)
        future_logits = apply_ridge_classifier(future_repr, beta)

        loss_future = F.cross_entropy(future_logits, y_future)
        loss_strength = F.mse_loss(pred_strength, future_strength)
        entropy = weight_entropy(weights) / np.log(max(int(weights.numel()), 2))
        loss = loss_future + lambda_strength * loss_strength - lambda_entropy * entropy

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        record = {
            "step": int(step),
            "loss_total": float(loss.detach().item()),
            "loss_future": float(loss_future.detach().item()),
            "loss_strength": float(loss_strength.detach().item()),
            "weight_entropy": float(entropy.detach().item()),
            "pred_strength": float(pred_strength.detach().item()),
            "future_strength": float(future_strength.detach().item()),
        }
        records.append(record)

        if step % max(log_every, 1) == 0 or step == 1 or step == steps:
            print(json.dumps(record, ensure_ascii=False))

        if float(loss.detach().item()) < best_loss:
            best_loss = float(loss.detach().item())
            Path(out_ckpt).parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "encoder_state_dict": encoder.state_dict(),
                "generator_state_dict": generator.state_dict(),
                "config": {
                    "num_labels": num_labels,
                    "repr_input_dim": repr_input_dim,
                    "history_windows": history_windows,
                    "concept_dim": concept_dim,
                    "encoder_hidden": encoder_hidden,
                    "context_hidden": context_hidden,
                    "sample_hidden": sample_hidden,
                    "ridge": ridge,
                },
                "best_loss": best_loss,
            }
            torch.save(payload, out_ckpt)

    meta_path = os.path.splitext(out_ckpt)[0] + ".json"
    Path(meta_path).write_text(
        json.dumps(
            {
                "checkpoint": out_ckpt,
                "best_loss": best_loss,
                "steps": steps,
                "history_windows": history_windows,
                "concept_dim": concept_dim,
                "ridge": ridge,
                "records_tail": records[-min(len(records), 10) :],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"checkpoint": out_ckpt, "meta": meta_path, "best_loss": best_loss}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
