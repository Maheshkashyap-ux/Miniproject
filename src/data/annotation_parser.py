"""Annotation format detection and adapters.

This module detects formats without claiming that a file is a segmentation mask.
Format-specific extraction should be implemented only after documentation/metadata
confirms the schema.
"""

from pathlib import Path

ANNOTATION_SUFFIXES = {
    ".json": "json",
    ".xml": "xml",
    ".csv": "csv",
    ".txt": "text",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".npy": "numpy",
    ".npz": "numpy_archive",
    ".pkl": "pickle",
}


def detect_annotation_format(path: Path) -> str:
    """Return a suffix-based format label or 'unknown'."""
    suffix = path.suffix.lower()
    if suffix in ANNOTATION_SUFFIXES:
        return ANNOTATION_SUFFIXES[suffix]
    if "mask" in path.name.lower() or "label" in path.name.lower():
        return "possible_mask_image"
    return "unknown"


def find_annotation_files(dataset_root: Path) -> list[Path]:
    """Find likely annotation, metadata, and mask files."""
    if not dataset_root.exists():
        return []
    annotation_suffixes = set(ANNOTATION_SUFFIXES)
    matches = []
    for path in dataset_root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in annotation_suffixes:
            matches.append(path)
    return sorted(matches)
