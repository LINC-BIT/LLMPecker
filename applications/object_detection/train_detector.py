from __future__ import annotations

import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from applications.object_detection.bdd100k import (
    BDDDetectionDataset,
    all_trainable,
    collate_fn,
    evaluate_map50,
    make_detector,
    move_targets_to_device,
    seed_all,
)


WORK_ROOT = Path(os.environ.get('DA_BDD_WORK_ROOT', 'data/streams/bdd100k'))
CKPT_PATH = Path(os.environ.get('DA_SOURCE_CKPT_OUT', os.environ.get('DA_SOURCE_CKPT', 'checkpoints/object_detection/source_fasterrcnn_bdd_daytime.pt')))
INIT_CKPT = os.environ.get('DA_INIT_CKPT', '').strip()


def train_one_epoch(model, loader, optimizer, device, epoch: int, log_every: int) -> float:
    model.train()
    total = 0.0
    n = 0
    for step, (images, targets) in enumerate(loader, start=1):
        images = [x.to(device) for x in images]
        targets = move_targets_to_device(targets, device)
        loss_dict = model(images, targets)
        loss = sum(v for v in loss_dict.values())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total += float(loss.detach().cpu())
        n += 1
        if step % log_every == 0:
            print(f'epoch={epoch} step={step}/{len(loader)} loss={total / max(n, 1):.4f}')
    return total / max(n, 1)


def main() -> None:
    seed_all(int(os.environ.get('DA_SEED', '1')))
    torch.set_num_threads(int(os.environ.get('DA_TORCH_THREADS', '4')))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_manifest = Path(os.environ.get('DA_TRAIN_MANIFEST', str(WORK_ROOT / 'manifests' / 'train_manifest.json')))
    val_manifest = Path(os.environ.get('DA_VAL_MANIFEST', str(WORK_ROOT / 'manifests' / 'val_manifest.json')))
    resize_short = int(os.environ.get('DA_DET_RESIZE_SHORT', '480'))
    max_size = int(os.environ.get('DA_DET_MAX_SIZE', '800'))
    train_limit = int(os.environ.get('DA_SOURCE_TRAIN_LIMIT', '0'))
    val_limit = int(os.environ.get('DA_SOURCE_VAL_LIMIT', '400'))
    batch_size = int(os.environ.get('DA_SOURCE_BATCH_SIZE', '2'))
    epochs = int(os.environ.get('DA_SOURCE_EPOCHS', '2'))
    lr = float(os.environ.get('DA_SOURCE_LR', '0.005'))
    num_workers = int(os.environ.get('DA_NUM_WORKERS', '2'))
    log_every = int(os.environ.get('DA_LOG_EVERY', '20'))

    train_ds = BDDDetectionDataset(train_manifest, domains=['daytime'], resize_short=resize_short, max_size=max_size, limit=train_limit, shuffle_seed=1)
    val_ds = BDDDetectionDataset(val_manifest, domains=['daytime'], resize_short=resize_short, max_size=max_size, limit=val_limit, shuffle_seed=2)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=num_workers, collate_fn=collate_fn)

    model = make_detector().to(device)
    if INIT_CKPT:
        init_path = Path(INIT_CKPT)
        if not init_path.exists():
            raise FileNotFoundError(f'DA_INIT_CKPT 不存在：{init_path}')
        init = torch.load(init_path, map_location='cpu')
        state = init['model'] if isinstance(init, dict) and 'model' in init else init
        model.load_state_dict(state, strict=True)
        print(f'loaded init checkpoint: {init_path}')
    all_trainable(model)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 2), gamma=0.2)

    best_map50 = -1.0
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, device, epoch, log_every)
        scheduler.step()
        metrics = evaluate_map50(model, val_loader, device, max_batches=int(os.environ.get('DA_SOURCE_EVAL_MAX_BATCHES', '0')))
        print(f'epoch={epoch} loss={loss:.4f} daytime_val_map50={metrics["map50"]:.4f}')
        if metrics['map50'] >= best_map50:
            best_map50 = metrics['map50']
            torch.save({
                'model': model.state_dict(),
                'epoch': epoch,
                'map50': best_map50,
                'elapsed_s': time.time() - start,
                'train_manifest': str(train_manifest),
                'val_manifest': str(val_manifest),
                'arch': os.environ.get('DA_DET_ARCH', 'resnet50_fpn'),
                'init_ckpt': INIT_CKPT,
            }, CKPT_PATH)
            print(f'saved: {CKPT_PATH}')
    print(f'best daytime source mAP@0.5={best_map50:.4f}, ckpt={CKPT_PATH}')


if __name__ == '__main__':
    main()
