"""Build a class-indexed ImageFolder from the SYNSIGNS training annotations."""

import argparse
import os
from pathlib import Path


def prepare(root, output):
    with (root / "train_labelling.txt").open(encoding="utf-8") as annotations:
        count = 0
        for line_number, line in enumerate(annotations, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) < 2:
                raise ValueError(f"Missing class ID on annotation line {line_number}")
            image = Path(fields[0])
            source = root / image
            class_id = int(fields[1])
            if class_id < 0 or image.is_absolute() or ".." in image.parts or not source.is_file():
                raise ValueError(f"Invalid class or image path on annotation line {line_number}: {line.strip()}")
            target = output / f"{class_id:05d}" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink() and target.resolve() == source.resolve():
                count += 1
                continue
            target.symlink_to(os.path.relpath(source, start=target.parent))
            count += 1
    if count == 0:
        raise ValueError("No SYNSIGNS training annotations were read")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/synsigns"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / "train_ImageFolder"
    print(f"Prepared {prepare(args.root, output)} SYNSIGNS images in {output}")


if __name__ == "__main__":
    main()
