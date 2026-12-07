from __future__ import annotations

import os
from pathlib import Path

from applications.object_detection.bdd100k import build_manifest, find_image_roots, find_label_jsons, maybe_extract_zip


DATA_ZIP_ROOT = Path(os.environ.get('DA_BDD_ZIP_ROOT', 'data/raw/bdd100k'))
LABEL_ZIP_ROOT = Path(os.environ.get('DA_BDD_LABEL_ZIP_ROOT', 'data/raw/bdd100k'))
WORK_ROOT = Path(os.environ.get('DA_BDD_WORK_ROOT', 'data/streams/bdd100k'))
DOMAINS = ['daytime', 'cloudy', 'rain', 'snow', 'night']


def main() -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    images_zip = DATA_ZIP_ROOT / 'bdd100k_images_100k.zip'
    label_zip_candidates = [
        LABEL_ZIP_ROOT / 'bdd100k_labels.zip',
        DATA_ZIP_ROOT / 'bdd100k_labels.zip',
        DATA_ZIP_ROOT / 'bdd100k_labels_images_det_20.zip',
    ]
    image_only_zip = DATA_ZIP_ROOT / 'bdd100k_det_20_labels.zip'

    if images_zip.exists():
        maybe_extract_zip(images_zip, WORK_ROOT / 'images_100k')
    elif image_only_zip.exists():
        # Some downloaded mirrors name the image subset this way; it contains jpg files, not labels.
        maybe_extract_zip(image_only_zip, WORK_ROOT / 'det_20_image_subset')

    extracted_label = False
    for labels_zip in label_zip_candidates:
        if labels_zip.exists():
            maybe_extract_zip(labels_zip, WORK_ROOT / f'labels_{labels_zip.stem}')
            extracted_label = True
    if not extracted_label:
        print(f'warning: no label zip found in {LABEL_ZIP_ROOT} or {DATA_ZIP_ROOT}')

    label_train, label_val = find_label_jsons(WORK_ROOT)
    image_roots = find_image_roots(WORK_ROOT)

    max_train = int(os.environ.get('DA_BDD_MAX_TRAIN_PER_DOMAIN', '0'))
    max_val = int(os.environ.get('DA_BDD_MAX_VAL_PER_DOMAIN', '0'))
    seed = int(os.environ.get('DA_SEED', '1'))

    train_counts = build_manifest(
        label_train,
        image_roots['train'],
        WORK_ROOT / 'manifests' / 'train_manifest.json',
        DOMAINS,
        max_per_domain=max_train,
        seed=seed,
    )
    val_counts = build_manifest(
        label_val,
        image_roots['val'],
        WORK_ROOT / 'manifests' / 'val_manifest.json',
        DOMAINS,
        max_per_domain=max_val,
        seed=seed,
    )

    print(f'BDD DA work root: {WORK_ROOT}')
    print(f'train labels: {label_train if not isinstance(label_train, list) else str(len(label_train)) + " json files"}')
    print(f'val labels: {label_val if not isinstance(label_val, list) else str(len(label_val)) + " json files"}')
    print(f'train image root: {image_roots["train"]}')
    print(f'val image root: {image_roots["val"]}')
    print(f'train counts: {train_counts}')
    print(f'val counts: {val_counts}')
    print(f'train manifest: {WORK_ROOT / "manifests" / "train_manifest.json"}')
    print(f'val manifest: {WORK_ROOT / "manifests" / "val_manifest.json"}')


if __name__ == '__main__':
    main()
