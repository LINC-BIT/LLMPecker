"""
Build GTSRB continual-drift target stream folders:
    clear / fog / rain / night

Output layout (ImageFolder):
    data/streams/gtsrb/<variant>/<class-id>/*.png

Run:
    python -m applications.image_classification.prepare_gtsrb
"""

import os
from pathlib import Path
from typing import Callable, Dict

from PIL import Image, ImageEnhance, ImageDraw


SRC_ROOT = Path(os.getenv('DA_GTSRB_IMAGES', 'data/raw/gtsrb/Final_Training/Images'))
OUT_ROOT = Path(os.getenv('DA_GTSRB_STREAM', 'data/streams/gtsrb'))


def _clear(img: Image.Image) -> Image.Image:
    return img


def _fog(img: Image.Image) -> Image.Image:
    # Simple fog effect: lower contrast + slight brightness lift.
    img = ImageEnhance.Contrast(img).enhance(0.72)
    img = ImageEnhance.Brightness(img).enhance(1.12)
    return img


def _rain(img: Image.Image) -> Image.Image:
    # Lightweight rain overlay.
    base = img.convert('RGB')
    w, h = base.size
    overlay = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    step = max(8, w // 28)
    for x in range(-h, w, step):
        draw.line((x, 0, x + h // 7, h), fill=(190, 190, 210, 70), width=1)
    mixed = Image.alpha_composite(base.convert('RGBA'), overlay).convert('RGB')
    mixed = ImageEnhance.Brightness(mixed).enhance(0.92)
    return mixed


def _night(img: Image.Image) -> Image.Image:
    # Night effect: darker + slight blue tone.
    base = ImageEnhance.Brightness(img).enhance(0.42).convert('RGB')
    w, h = base.size
    blue = Image.new('RGB', (w, h), (18, 28, 60))
    return Image.blend(base, blue, alpha=0.25)


VARIANTS: Dict[str, Callable[[Image.Image], Image.Image]] = {
    'clear': _clear,
    'fog': _fog,
    'rain': _rain,
    'night': _night,
}


def build_variant(variant: str, fn: Callable[[Image.Image], Image.Image]) -> int:
    src_classes = sorted([p for p in SRC_ROOT.iterdir() if p.is_dir()])
    out_variant = OUT_ROOT / variant
    out_variant.mkdir(parents=True, exist_ok=True)
    n = 0
    for cls_dir in src_classes:
        dst_cls = out_variant / cls_dir.name
        dst_cls.mkdir(parents=True, exist_ok=True)
        for img_path in sorted(cls_dir.glob('*')):
            if img_path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.ppm', '.bmp'}:
                continue
            out_path = dst_cls / (img_path.stem + '.png')
            if out_path.exists():
                n += 1
                continue
            with Image.open(img_path) as im:
                out_im = fn(im.convert('RGB'))
                out_im.save(out_path)
            n += 1
    return n


if __name__ == '__main__':
    if not SRC_ROOT.exists():
        raise FileNotFoundError(f'GTSRB source path not found: {SRC_ROOT}')
    for name, fn in VARIANTS.items():
        count = build_variant(name, fn)
        print(f'[{name}] prepared {count} images')
    print(f'All stream folders prepared in: {OUT_ROOT}')
