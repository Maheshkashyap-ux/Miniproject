"""Inspect WoundTrack Edge raw datasets and generate reproducible reports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.annotation_parser import detect_annotation_format, find_annotation_files
from src.data.dataset_loader import iter_image_files
from src.data.dataset_statistics import dimension_distribution
from src.data.dataset_validator import (
    find_filename_mismatches,
    summarize_duplicate_groups,
    validate_dataset_summary,
)

DATASETS = ("lower_limb_v3", "ebis", "surgwound", "co2wounds")


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_dataset(raw_root: Path, dataset_name: str) -> dict:
    root = raw_root / dataset_name
    image_paths = list(iter_image_files(root))
    annotation_paths = find_annotation_files(root)
    dimensions: list[tuple[int, int]] = []
    format_counts: dict[str, int] = defaultdict(int)
    hash_groups: dict[str, list[str]] = defaultdict(list)
    unreadable_images: list[str] = []

    for path in image_paths:
        format_counts[path.suffix.lower()] += 1
        try:
            with Image.open(path) as image:
                width, height = image.size
                dimensions.append((width, height))
        except (UnidentifiedImageError, OSError):
            unreadable_images.append(display_path(path))
        hash_groups[file_hash(path)].append(display_path(path))

    duplicate_count, duplicate_details = summarize_duplicate_groups(hash_groups)
    annotation_formats = defaultdict(int)
    for path in annotation_paths:
        annotation_formats[detect_annotation_format(path)] += 1

    # Filename comparison is only a possible-match signal. It is not proof of pairing.
    image_stems = [path.stem.lower() for path in image_paths]
    mask_candidates = [
        path.stem.lower().replace("_mask", "").replace("-mask", "")
        for path in root.rglob("*")
        if path.is_file()
        and (
            "mask" in path.stem.lower()
            or "label" in path.stem.lower()
            or path.suffix.lower() in {".npy", "npz"}
        )
    ]
    mismatches = find_filename_mismatches(image_stems, mask_candidates)

    summary = {
        "name": dataset_name,
        "root": display_path(root),
        "exists": root.exists(),
        "image_count": len(image_paths),
        "unreadable_image_count": len(unreadable_images),
        "unreadable_images": unreadable_images,
        "annotation_file_count": len(annotation_paths),
        "annotation_formats": dict(sorted(annotation_formats.items())),
        "image_formats": dict(sorted(format_counts.items())),
        "dimensions": dimension_distribution(dimensions),
        "duplicate_image_groups": duplicate_count,
        "duplicate_details": duplicate_details,
        "possible_filename_mismatches": mismatches,
        "labelled_segmentation_count": 0,
        "unlabelled_segmentation_count": len(image_paths),
        "class_distribution": {},
        "notes": [
            "Folder names are not used to infer wound categories.",
            "Segmentation labels remain unconfirmed until an annotation adapter validates them.",
        ],
    }
    validation = validate_dataset_summary(summary)
    summary["validation_errors"] = validation.errors
    summary["validation_warnings"] = validation.warnings
    summary["is_valid"] = validation.is_valid
    return summary


def write_reports(summaries: list[dict], output_root: Path) -> tuple[Path, Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / "dataset_inspection.json"
    csv_path = output_root / "dataset_summary.csv"

    json_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    columns = [
        "name", "root", "exists", "image_count", "unreadable_image_count",
        "annotation_file_count", "labelled_segmentation_count",
        "unlabelled_segmentation_count", "duplicate_image_groups",
        "possible_filename_mismatches", "validation_errors", "validation_warnings",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for summary in summaries:
            row = {key: summary.get(key, "") for key in columns}
            row["possible_filename_mismatches"] = len(summary["possible_filename_mismatches"])
            row["validation_errors"] = len(summary["validation_errors"])
            row["validation_warnings"] = len(summary["validation_warnings"])
            writer.writerow(row)
    return json_path, csv_path


def print_report(summaries: list[dict]) -> None:
    print("WoundTrack Edge - Dataset Inspection Report")
    print("=" * 45)
    for summary in summaries:
        print(f"\nDataset: {summary['name']}")
        print(f"  Root: {summary['root']} ({'exists' if summary['exists'] else 'missing'})")
        print(f"  Images: {summary['image_count']}")
        print(f"  Annotation files: {summary['annotation_file_count']}")
        print(f"  Confirmed segmentation labels: {summary['labelled_segmentation_count']}")
        print(f"  Unconfirmed/unlabelled images: {summary['unlabelled_segmentation_count']}")
        print(f"  Duplicate image groups: {summary['duplicate_image_groups']}")
        print(f"  Possible filename mismatches: {len(summary['possible_filename_mismatches'])}")
        for warning in summary["validation_warnings"]:
            print(f"  WARNING: {warning}")
        for error in summary["validation_errors"]:
            print(f"  ERROR: {error}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect raw WoundTrack Edge datasets")
    parser.add_argument("--raw-root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "metadata")
    args = parser.parse_args()

    summaries = [inspect_dataset(args.raw_root, name) for name in DATASETS]
    json_path, csv_path = write_reports(summaries, args.output)
    print_report(summaries)
    print(f"\nReports:")
    print(f"  {json_path.relative_to(PROJECT_ROOT)}")
    print(f"  {csv_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
