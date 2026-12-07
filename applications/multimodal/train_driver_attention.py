from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.multimodal.driver_attention import (
    DATA_ROOT_DEFAULT,
    MODEL_ROOT_DEFAULT,
    SOURCE_CKPT_DEFAULT,
    SOURCE_TRAIN_FILE,
    SOURCE_VAL_FILE,
    collate_multimodal,
    evaluate_accuracy,
    load_jsonl_dataset,
    load_vilt_processor,
    sample_subset,
    save_checkpoint,
    set_seed,
    supervised_step,
    MultimodalViltClassifier,
)

set_random_seed(1)
set_seed(1)
torch.set_num_threads(4)


def _make_loader(data_root: str, filename: str, sample_n: int, batch_size: int, workers: int, seed: int, processor, shuffle: bool):
    ds = load_jsonl_dataset(data_root, filename)
    if sample_n > 0:
        ds = sample_subset(ds, sample_n, seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        collate_fn=lambda batch: collate_multimodal(batch, processor),
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = os.environ.get("DA_BDDA_ROOT", DATA_ROOT_DEFAULT)
    model_root = os.environ.get("DA_VILT_MODEL_ROOT", MODEL_ROOT_DEFAULT)
    out_ckpt = os.environ.get("DA_SOURCE_CKPT_OUT", SOURCE_CKPT_DEFAULT)
    epochs = int(os.environ.get("DA_SOURCE_EPOCHS", "2"))
    batch_size = int(os.environ.get("DA_SOURCE_BATCH_SIZE", "16"))
    workers = int(os.environ.get("DA_SOURCE_NUM_WORKERS", "4"))
    lr = float(os.environ.get("DA_SOURCE_LR", "1e-5"))
    weight_decay = float(os.environ.get("DA_SOURCE_WD", "1e-4"))
    train_n = int(os.environ.get("DA_SOURCE_TRAIN_SAMPLES", "0"))
    val_n = int(os.environ.get("DA_SOURCE_VAL_SAMPLES", "0"))
    log_every = int(os.environ.get("DA_SOURCE_LOG_EVERY", "100"))

    processor = load_vilt_processor(model_root)
    train_loader = _make_loader(data_root, SOURCE_TRAIN_FILE, train_n, batch_size, workers, 1, processor, True)
    val_loader = _make_loader(data_root, SOURCE_VAL_FILE, val_n, batch_size, workers, 2, processor, False)

    model = MultimodalViltClassifier(model_root=model_root).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_acc = -1.0
    best_state = None
    history = []
    global_step = 0
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        batch_count = 0
        for batch in train_loader:
            loss = supervised_step(model, batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().item())
            batch_count += 1
            global_step += 1
            if global_step % max(log_every, 1) == 0:
                logger.info(
                    f"[source-pretrain] epoch={epoch + 1}/{epochs} step={global_step} "
                    f"loss={loss_sum / max(batch_count, 1):.4f}"
                )

        val_acc = evaluate_accuracy(model, val_loader, device)
        train_loss = loss_sum / max(batch_count, 1)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_acc": float(val_acc)})
        logger.info(f"[source-pretrain] epoch={epoch + 1}/{epochs} train_loss={train_loss:.4f} val_acc={val_acc:.4f}")
        if val_acc >= best_acc:
            best_acc = float(val_acc)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("source pretraining produced no checkpoint state")

    model.load_state_dict(best_state, strict=False)
    save_checkpoint(
        out_ckpt,
        model,
        meta={
            "task": "BDD-A-proxy-multimodal-da",
            "metric": "accuracy",
            "best_val_acc": float(best_acc),
            "history": history,
            "data_root": data_root,
            "model_root": model_root,
        },
    )

    summary = {
        "best_val_acc": float(best_acc),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "train_samples": train_n,
        "val_samples": val_n,
        "checkpoint": out_ckpt,
    }
    Path(out_ckpt).with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
