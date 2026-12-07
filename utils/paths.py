"""Portable paths stored in dataset manifests."""

import os
from pathlib import Path
from typing import Union


PathLike = Union[str, Path]


def manifest_reference(asset: PathLike, manifest: PathLike) -> str:
    """Write the asset path relative to the manifest directory."""
    return os.path.relpath(asset, start=Path(manifest).parent)


def resolve_manifest_reference(asset: PathLike, manifest: PathLike) -> str:
    """Read a portable reference or a legacy absolute/checkout-relative path."""
    path = Path(asset)
    if path.is_absolute():
        return str(path)
    relative_to_manifest = Path(os.path.normpath(Path(manifest).parent / path))
    if relative_to_manifest.exists() or not path.exists():
        return str(relative_to_manifest)
    return str(path)
