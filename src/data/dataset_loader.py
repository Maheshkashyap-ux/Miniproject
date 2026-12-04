"""Dataset discovery and summary loading utilities."""

from pathlib import Path
from typing import Iterator

IMAGE_SUFFIXES = {
    ".bmp", ".dib", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp",
}

MASK_SUFFIXES = {
    ".bmp", ".png", ".tif", ".tiff", ".npy", ".npz",
}


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def iter_image_files(root: Path) -> Iterator[Path]:
    if not root.exists():
        return
    yield from sorted(path for path in root.rglob("*") if is_image_file(path))
