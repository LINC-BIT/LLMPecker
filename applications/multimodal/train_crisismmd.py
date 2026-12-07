from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from utils.common.log import logger
from utils.dl.common.env import set_random_seed

from applications.multimodal.crisismmd import (
    CRISIS_ROOT_DEFAULT,
    DEFAULT_SOURCE_EVENTS,
    MODEL_ROOT_DEFAULT,
    SOURCE_CKPT_DEFAULT,
    SPLIT_ROOT_DEFAULT,
    CrisisMMDViltClassifier,
    evaluate_metrics,
    load_crisismmd_rows,
    load_vilt_processor,
    make_dataloader,
    parse_events,
    sample_rows,
    save_checkpoint,
    set_seed,
    supervised_step,
)

set_random_seed(1)
set_seed(1)
torch.set_num_threads(4)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_root = os.environ.get("CL_CRISIS_SPLIT_ROOT", SPLIT_ROOT_DEFAULT)
    os.environ.setdefault("CL_CRISIS_ROOT", CRISIS_ROOT_DEFAULT)
    model_root = os.environ.get("CL_VILT_MODEL_ROOT", MODEL_ROOT_DEFAULT)
    out_ckpt = os.environ.get("CL_SOURCE_CKPT_OUT", SOURCE_CKPT_DEFAULT)
    source_events = parse_events(os.environ.get("CL_SOURCE_EVENTS"), DEFAULT_SOURCE_EVENTS)
    epochs = int(os.environ.get("CL_SOURCE_EPOCHS", "2"))
    batch_size = int(os.environ.get("CL_SOURCE_BATCH_SIZE", "16"))
    workers = int(os.environ.get("CL_SOURCE_NUM_WORKERS", "4"))
    lr = float(os.environ.get("CL_SOURCE_LR", "1e-5"))
    wd = float(os.environ.get("CL_SOURCE_WD", "1e-4"))
    train_n = int(os.environ.get("CL_SOURCE_TRAIN_SAMPLES", "0"))
    val_n = int(os.environ.get("CL_SOURCE_VAL_SAMPLES", "0"))
    log_every = int(os.environ.get("CL_SOURCE_LOG_EVERY", "50"))

    train_rows = load_crisismmd_rows(split_root, ["train"], source_events)
    val_rows = load_crisismmd_rows(split_root, ["dev"], source_events)
    train_rows = sample_rows(train_rows, train_n, 11)
    val_rows = sample_rows(val_rows, val_n, 12)

    processor = load_vilt_processor(model_root)
    train_loader = make_dataloader(train_rows, batch_size, workers, True, processor)
    val_loader = make_dataloader(val_rows, batch_size, workers, False, processor)
    model = CrisisMMDViltClassifier(model_root=model_root).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    best = -1.0
    best_state = None
    history = []
    step = 0
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        cnt = 0
        for batch in train_loader:
            loss = supervised_step(model, batch, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach().item())
            cnt += 1
            step += 1
            if step % max(log_every, 1) == 0:
                logger.info(f"[source-pretrain-cl] epoch={epoch+1}/{epochs} step={step} loss={loss_sum/max(cnt,1):.4f}")
        metrics = evaluate_metrics(model, val_loader, device)
        train_loss = loss_sum / max(cnt, 1)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, **metrics})
        logger.info(f"[source-pretrain-cl] epoch={epoch+1}/{epochs} train_loss={train_loss:.4f} acc={metrics['acc']:.4f} f1={metrics['macro_f1']:.4f}")
        score = metrics["macro_f1"]
        if score >= best:
            best = float(score)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("source pretraining produced no checkpoint")
    model.load_state_dict(best_state, strict=False)
    meta = {
        "task": "CrisisMMD-humanitarian-multimodal-cl",
        "source_events": source_events,
        "metric": "macro_f1+accuracy",
        "best_macro_f1": best,
        "history": history,
        "model_root": model_root,
        "split_root": split_root,
    }
    save_checkpoint(out_ckpt, model, meta)
    summary = {"checkpoint": out_ckpt, "source_events": source_events, "best_macro_f1": best, "history": history[-3:]}
    Path(out_ckpt).with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
