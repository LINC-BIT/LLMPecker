"""
Build Cityscapes continual-drift target stream folders:
    clear / fog / rain / night

Output layout:
    data/streams/cityscapes/<variant>/
      images/<city>/*_leftImg8bit.png
      labels/<city>/*_gtFine_labelIds.png
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, Tuple

from PIL import Image, ImageEnhance, ImageDraw


CITYSCAPES_ROOT = Path(os.getenv('DA_CITYSCAPES_ROOT', 'data/raw/cityscapes'))
SPLIT = os.environ.get('DA_TARGET_SPLIT', 'val')
OUT_ROOT = Path(os.getenv('DA_CITYSCAPES_STREAM', 'data/streams/cityscapes'))


def _clear(img: Image.Image) -> Image.Image:
    return img


def _fog(img: Image.Image) -> Image.Image:
    img = ImageEnhance.Contrast(img).enhance(0.72)
    img = ImageEnhance.Brightness(img).enhance(1.10)
    return img


def _rain(img: Image.Image) -> Image.Image:
    base = img.convert('RGB')
    w, h = base.size
    overlay = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    step = max(12, w // 40)
    for x in range(-h, w, step):
        draw.line((x, 0, x + h // 8, h), fill=(190, 190, 210, 65), width=1)
    mixed = Image.alpha_composite(base.convert('RGBA'), overlay).convert('RGB')
    mixed = ImageEnhance.Brightness(mixed).enhance(0.92)
    return mixed


def _night(img: Image.Image) -> Image.Image:
    base = ImageEnhance.Brightness(img).enhance(0.40).convert('RGB')
    w, h = base.size
    blue = Image.new('RGB', (w, h), (18, 28, 60))
    return Image.blend(base, blue, alpha=0.24)


VARIANTS: Dict[str, Callable[[Image.Image], Image.Image]] = {
    'clear': _clear,
    'fog': _fog,
    'rain': _rain,
    'night': _night,
}


def _iter_city_pairs(root: Path, split: str):
    images_root = root / 'leftImg8bit' / split
    labels_root = root / 'gtFine' / split
    if not images_root.exists() or not labels_root.exists():
        raise FileNotFoundError(f'Cityscapes split not found: {images_root} / {labels_root}')
    for city_dir in sorted([p for p in images_root.iterdir() if p.is_dir()]):
        l_city = labels_root / city_dir.name
        if not l_city.exists():
            continue
        for img_path in sorted(city_dir.glob('*_leftImg8bit.png')):
            stem = img_path.name.replace('_leftImg8bit.png', '')
            label_path = l_city / f'{stem}_gtFine_labelIds.png'
            if label_path.exists():
                yield city_dir.name, img_path, label_path


def build_variant(variant: str, fn: Callable[[Image.Image], Image.Image]) -> Tuple[int, int]:
    out_variant = OUT_ROOT / variant
    n_img = 0
    n_skip = 0
    for city, img_path, label_path in _iter_city_pairs(CITYSCAPES_ROOT, SPLIT):
        out_img_dir = out_variant / 'images' / city
        out_lab_dir = out_variant / 'labels' / city
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lab_dir.mkdir(parents=True, exist_ok=True)
        out_img = out_img_dir / img_path.name
        out_lab = out_lab_dir / label_path.name

        if not out_img.exists():
            with Image.open(img_path) as im:
                fn(im.convert('RGB')).save(out_img)
            n_img += 1
        else:
            n_skip += 1

        if not out_lab.exists():
            with Image.open(label_path) as lab:
                lab.save(out_lab)
    return n_img, n_skip


if __name__ == '__main__':
    if not CITYSCAPES_ROOT.exists():
        raise FileNotFoundError(f'Cityscapes root not found: {CITYSCAPES_ROOT}')
    for name, fn in VARIANTS.items():
        c_new, c_skip = build_variant(name, fn)
        print(f'[{name}] generated={c_new} skipped_existing={c_skip}')
    print(f'All stream folders prepared in: {OUT_ROOT}')
