"""Dataset quality, duplicate, split, and audit utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image, UnidentifiedImageError


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_duplicate_files(paths: list[Path]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for path in paths:
        try:
            digest = sha256_file(path)
        except OSError:
            continue
        groups.setdefault(digest, []).append(str(path))
    return {digest: names for digest, names in groups.items() if len(names) > 1}


def validate_image(path: Path) -> dict:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
            channels = len(image.getbands())
            return {"valid": True, "width": width, "height": height, "channels": channels}
    except (UnidentifiedImageError, OSError) as exc:
        return {"valid": False, "error": str(exc)}


def audit_missing_files(paths: list[Path]) -> list[str]:
    return [str(path) for path in paths if not path.is_file()]
