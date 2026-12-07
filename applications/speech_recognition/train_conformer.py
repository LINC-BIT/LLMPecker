from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from utils.dl.common.env import set_random_seed
from utils.common.log import logger

from applications.speech_recognition.audio_data import (
    BASE_NEMO_DEFAULT,
    SOURCE_CKPT_DEFAULT,
    STREAM_ROOT_DEFAULT,
    LibriSpeechStreamDataset,
    collate_audio,
    ctc_loss,
    encode_texts,
    forward_ctc,
    get_vocabulary,
    load_jsonl,
    sample_subset,
)


set_random_seed(1)
torch.set_num_threads(4)


def _stabilize_cuda():
    if os.environ.get('DA_DISABLE_CUDNN', '1') == '1':
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _disable_spec_augment(model):
    if os.environ.get('DA_DISABLE_SPEC_AUG', '1') == '1' and hasattr(model, 'spec_augmentation'):
        model.spec_augmentation = None


def main():
    import nemo.collections.asr as nemo_asr

    _stabilize_cuda()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base_nemo = os.environ.get('DA_BASE_NEMO', BASE_NEMO_DEFAULT)
    stream_root = os.environ.get('DA_ASR_STREAM_ROOT', STREAM_ROOT_DEFAULT)
    out_ckpt = os.environ.get('DA_SOURCE_CKPT_OUT', SOURCE_CKPT_DEFAULT)
    epochs = int(os.environ.get('DA_SOURCE_EPOCHS', '1'))
    bs = int(os.environ.get('DA_SOURCE_BATCH_SIZE', '4'))
    workers = int(os.environ.get('DA_SOURCE_NUM_WORKERS', '2'))
    samples = int(os.environ.get('DA_SOURCE_TRAIN_SAMPLES', '2000'))
    lr = float(os.environ.get('DA_SOURCE_LR', '1e-5'))

    rows = load_jsonl(os.path.join(stream_root, 'source_train.jsonl'))
    ds = LibriSpeechStreamDataset(rows, domain='clean_speakers', max_seconds=float(os.environ.get('DA_MAX_AUDIO_SECONDS', '18')))
    if samples > 0:
        ds = sample_subset(ds, samples, seed=123)
    loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True, collate_fn=collate_audio)

    model = nemo_asr.models.EncDecCTCModel.restore_from(base_nemo, map_location='cpu')
    _disable_spec_augment(model)
    model.to(device)
    model.train()
    vocab = get_vocabulary(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    global_step = 0
    for epoch in range(epochs):
        for batch in loader:
            audio = batch['audio'].to(device, non_blocking=True)
            audio_len = batch['audio_len'].to(device, non_blocking=True)
            targets, target_len = encode_texts(batch['text'], vocab, device, model=model)
            log_probs, encoded_len = forward_ctc(model, audio, audio_len)
            loss = ctc_loss(model, log_probs, encoded_len, targets, target_len)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            global_step += 1
            if global_step % int(os.environ.get('DA_SOURCE_LOG_EVERY', '20')) == 0:
                logger.info(f'[source] epoch={epoch} step={global_step} loss={float(loss.detach().item()):.4f}')

    Path(out_ckpt).parent.mkdir(parents=True, exist_ok=True)
    model.save_to(out_ckpt)
    meta = {
        'base_nemo': base_nemo,
        'out_ckpt': out_ckpt,
        'epochs': epochs,
        'batch_size': bs,
        'samples': samples,
        'lr': lr,
        'global_step': global_step,
    }
    Path(out_ckpt + '.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

