
from __future__ import annotations

import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from applications.object_detection.glip_bdd import (
    GLIPBDDDetectionDataset,
    evaluate_map50,
    glip_collate,
    load_glip_cfg,
    make_glip_model,
    optimizer_for_trainable,
    seed_all,
    set_glip_all_trainable,
    set_glip_trainable,
    train_loss,
)

WORK_ROOT = Path(os.environ.get('DA_BDD_WORK_ROOT', 'data/streams/bdd100k'))
CKPT_PATH = Path(os.environ.get('DA_SOURCE_CKPT', 'checkpoints/object_detection/source_glip_t_bdd_daytime.pt'))


def main() -> None:
    seed_all(int(os.environ.get('DA_SEED', '1')))
    torch.set_num_threads(int(os.environ.get('DA_TORCH_THREADS', '4')))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = load_glip_cfg(device=str(device))

    train_manifest = Path(os.environ.get('DA_TRAIN_MANIFEST', str(WORK_ROOT / 'manifests' / 'train_manifest.json')))
    val_manifest = Path(os.environ.get('DA_VAL_MANIFEST', str(WORK_ROOT / 'manifests' / 'val_manifest.json')))
    train_limit = int(os.environ.get('DA_SOURCE_TRAIN_LIMIT', '0'))
    val_limit = int(os.environ.get('DA_SOURCE_VAL_LIMIT', '500'))
    batch_size = int(os.environ.get('DA_SOURCE_BATCH_SIZE', '1'))
    epochs = int(os.environ.get('DA_SOURCE_EPOCHS', '2'))
    lr = float(os.environ.get('DA_SOURCE_LR', '1e-5'))
    workers = int(os.environ.get('DA_NUM_WORKERS', '2'))
    log_every = int(os.environ.get('DA_LOG_EVERY', '20'))

    train_ds = GLIPBDDDetectionDataset(train_manifest, cfg, domains=['daytime'], limit=train_limit, shuffle_seed=1)
    val_ds = GLIPBDDDetectionDataset(val_manifest, cfg, domains=['daytime'], limit=val_limit, shuffle_seed=2)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, collate_fn=glip_collate)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=glip_collate)

    model = make_glip_model(cfg=cfg, device=device)
    if bool(int(os.environ.get('DA_GLIP_FULL_FINETUNE', '0'))):
        set_glip_all_trainable(model, freeze_language=bool(int(os.environ.get('DA_FREEZE_LANGUAGE', '1'))))
    else:
        comps = [x.strip() for x in os.environ.get('DA_SOURCE_COMPONENTS', 'dyhead,swin_stage4').split(',') if x.strip()]
        set_glip_trainable(model, comps)
    optimizer = optimizer_for_trainable(model, lr=lr, weight_decay=float(os.environ.get('DA_WEIGHT_DECAY', '1e-4')))
    if optimizer is None:
        raise RuntimeError('no trainable GLIP parameters selected')

    best_map50 = -1.0
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for step, (images, targets) in enumerate(train_loader, start=1):
            loss, loss_dict = train_loss(model, images, targets, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], float(os.environ.get('DA_CLIP_GRAD', '1.0')))
            optimizer.step()
            total += float(loss.detach().cpu())
            n += 1
            if step % log_every == 0:
                print(f'epoch={epoch} step={step}/{len(train_loader)} loss={total / max(n, 1):.4f}')
        metrics = evaluate_map50(model, val_loader, cfg, device, max_batches=int(os.environ.get('DA_SOURCE_EVAL_MAX_BATCHES', '0')))
        avg_loss = total / max(n, 1)
        print(f'epoch={epoch} loss={avg_loss:.4f} daytime_val_map50={metrics["map50"]:.4f}')
        if metrics['map50'] >= best_map50:
            best_map50 = metrics['map50']
            torch.save({
                'model': model.state_dict(),
                'epoch': epoch,
                'map50': best_map50,
                'elapsed_s': time.time() - start,
                'cfg_file': os.environ.get('DA_GLIP_CONFIG', ''),
                'glip_weight': os.environ.get('DA_GLIP_WEIGHT', ''),
            }, CKPT_PATH)
            print(f'saved: {CKPT_PATH}')
    print(f'best source daytime mAP@0.5={best_map50:.4f}, ckpt={CKPT_PATH}')


if __name__ == '__main__':
    main()
