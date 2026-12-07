from __future__ import annotations

import json
import os
from pathlib import Path

from utils.paths import manifest_reference


LIBRISPEECH_ROOT_DEFAULT = 'data/raw/librispeech'
OUT_DIR_DEFAULT = 'data/streams/librispeech'
DOMAINS = ['clean_speakers', 'speed_perturb', 'vehicle_noise', 'volume_shift']


def _duration(path: Path) -> float:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return float(info.frames / info.samplerate)
    except Exception:
        return -1.0


def _collect_split(root: Path, split: str):
    split_root = root / split
    if not split_root.exists():
        raise FileNotFoundError(f'Missing LibriSpeech split: {split_root}')
    rows = []
    for trans_path in sorted(split_root.glob('*/*/*.trans.txt')):
        with trans_path.open('r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                utt_id, text = line.split(' ', 1)
                speaker = utt_id.split('-')[0]
                flac = trans_path.parent / f'{utt_id}.flac'
                if flac.exists():
                    rows.append(
                        {
                            'audio_filepath': str(flac),
                            'duration': _duration(flac),
                            'text': text.lower(),
                            'speaker': speaker,
                            'utt_id': utt_id,
                            'split': split,
                        }
                    )
    if not rows:
        raise RuntimeError(f'No utterances collected from {split_root}')
    return rows


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            reference = manifest_reference(row['audio_filepath'], path)
            f.write(json.dumps(dict(row, audio_filepath=reference), ensure_ascii=False) + '\n')


def main():
    root = Path(os.environ.get('DA_LIBRISPEECH_ROOT', LIBRISPEECH_ROOT_DEFAULT))
    out_dir = Path(os.environ.get('DA_ASR_STREAM_ROOT', OUT_DIR_DEFAULT))
    source_split = os.environ.get('DA_SOURCE_SPLIT', 'train-clean-100')
    eval_split = os.environ.get('DA_EVAL_SPLIT', 'test-clean')
    max_source = int(os.environ.get('DA_MAX_SOURCE_MANIFEST_SAMPLES', '0'))
    max_eval = int(os.environ.get('DA_MAX_EVAL_MANIFEST_SAMPLES', '0'))

    source_rows = _collect_split(root, source_split)
    eval_rows = _collect_split(root, eval_split)
    if max_source > 0:
        source_rows = source_rows[:max_source]
    if max_eval > 0:
        eval_rows = eval_rows[:max_eval]

    _write_jsonl(out_dir / 'source_train.jsonl', source_rows)
    for domain in DOMAINS:
        rows = [dict(r, domain=domain) for r in eval_rows]
        _write_jsonl(out_dir / f'{domain}.jsonl', rows)
    meta = {
        'librispeech_root': manifest_reference(root, out_dir / 'meta.json'),
        'source_split': source_split,
        'eval_split': eval_split,
        'num_source': len(source_rows),
        'num_eval_per_domain': len(eval_rows),
        'domains': DOMAINS,
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

