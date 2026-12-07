from __future__ import annotations

import json
import os
from pathlib import Path

from applications.dialogue_generation.multiwoz import DATA_ROOT_DEFAULT, STREAM_ROOT_DEFAULT, extract_examples, write_jsonl


def main():
    data_root = os.environ.get('DA_MULTIWOZ_ROOT', DATA_ROOT_DEFAULT)
    out_root = Path(os.environ.get('DA_DG_STREAM_ROOT', STREAM_ROOT_DEFAULT))
    examples = extract_examples(data_root)
    out_root.mkdir(parents=True, exist_ok=True)
    meta = {'data_root': data_root, 'out_root': str(out_root), 'counts': {}}
    for name, rows in examples.items():
        # For target streams use all splits; source_train remains taxi-only source data.
        write_jsonl(str(out_root / f'{name}.jsonl'), rows)
        meta['counts'][name] = len(rows)
    (out_root / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
