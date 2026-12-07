"""Generate reproducible image-level manifests for the verified dataset tasks."""

from __future__ import annotations

import csv
import hashlib
import random
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw"
SPLIT_ROOT = PROJECT_ROOT / "data" / "splits"
SEED = 42


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dhash(path: Path, hash_size: int = 8) -> int:
    image = Image.open(path).convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = list(image.get_flattened_data())
    value = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for column in range(hash_size):
            if pixels[offset + column] > pixels[offset + column + 1]:
                value |= 1 << (row * hash_size + column)
    return value


def hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def assign_perceptual_groups(records: list[dict], threshold: int = 5) -> list[dict]:
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    hashes = [dhash(Path(record["image_path"])) for record in records]
    for left in range(len(records)):
        for right in range(left + 1, len(records)):
            if hamming(hashes[left], hashes[right]) <= threshold:
                union(left, right)

    group_roots = {}
    for index, record in enumerate(records):
        root = find(index)
        group_roots.setdefault(root, f"dh-{root:08x}")
        record["group_id"] = group_roots[root]
    return records


def assign_grouped_split(records: list[dict], seed: int = SEED) -> None:
    assign_perceptual_groups(records)
    grouped_indices = {}
    for index, record in enumerate(records):
        grouped_indices.setdefault(record["group_id"], []).append(index)

    group_keys = sorted(grouped_indices)
    random.Random(seed).shuffle(group_keys)
    train_end = int(len(group_keys) * 0.70)
    val_end = int(len(group_keys) * 0.85)

    assignment = {}
    for group_key in group_keys[:train_end]:
        for index in grouped_indices[group_key]:
            assignment[index] = "train"
    for group_key in group_keys[train_end:val_end]:
        for index in grouped_indices[group_key]:
            assignment[index] = "validation"
    for group_key in group_keys[val_end:]:
        for index in grouped_indices[group_key]:
            assignment[index] = "test"

    for index, record in enumerate(records):
        record["split"] = assignment[index]


def split_indices(count: int, seed: int = SEED) -> dict[int, str]:
    indices = list(range(count))
    random.Random(seed).shuffle(indices)
    train_end = int(count * 0.70)
    val_end = int(count * 0.85)
    result = {}
    for index in indices[:train_end]:
        result[index] = "train"
    for index in indices[train_end:val_end]:
        result[index] = "validation"
    for index in indices[val_end:]:
        result[index] = "test"
    return result


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prepare_classification() -> list[dict]:
    root = RAW_ROOT / "lower_limb_v3"
    wound_root = root / "wound_main"
    normal_root = root / "Nomal"

    seen_hashes: set[str] = set()
    records = []
    for label, folder in (("Wound", wound_root), ("Healthy", normal_root)):
        for path in sorted(folder.glob("*.jpg")):
            digest = sha256(path)
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            records.append({
                "image_path": str(path),
                "mask_path": "",
                "label": label,
                "dataset_source": "lower_limb_v3",
                "group_id": digest,
            })

    assign_grouped_split(records)

    for split in ("train", "validation", "test"):
        split_rows = [row for row in records if row["split"] == split]
        filename_split = "val" if split == "validation" else split
        write_csv(
            SPLIT_ROOT / f"classification_{filename_split}.csv",
            split_rows,
            ["image_path", "mask_path", "label", "dataset_source", "group_id", "split"],
        )
    return records


def prepare_segmentation() -> list[dict]:
    records = []

    lower_root = RAW_ROOT / "lower_limb_v3"
    lower_images = lower_root / "wound_main"
    lower_masks = lower_root / "wound_mask"
    seen_image_hashes: set[str] = set()

    for image_path in sorted(lower_images.glob("*.jpg")):
        suffix = image_path.stem.rsplit("-", 1)[-1]
        mask_path = lower_masks / f"wound_mask-{suffix}.jpg"
        if not mask_path.exists():
            continue
        image_digest = sha256(image_path)
        if image_digest in seen_image_hashes:
            continue
        seen_image_hashes.add(image_digest)

        mask = np.asarray(Image.open(mask_path).convert("L"))
        binary = mask >= 127
        foreground_fraction = float(binary.mean())
        if foreground_fraction <= 0.0 or foreground_fraction >= 1.0:
            continue

        records.append({
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "label": "Wound",
            "dataset_source": "lower_limb_v3",
            "group_id": image_digest,
            "mask_conversion": "grayscale_threshold_127",
        })

    co2_root = RAW_ROOT / "co2wounds"
    image_root = co2_root / "JPEGImages"
    mask_root = co2_root / "Mask"

    for image_path in sorted(image_root.glob("*")):
        if not image_path.is_file():
            continue
        mask_path = mask_root / image_path.name
        if not mask_path.exists():
            continue
        mask = np.asarray(Image.open(mask_path).convert("L"))
        unique = set(np.unique(mask).tolist())
        if unique not in ({0, 255}, {0}, {255}):
            continue
        records.append({
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "label": "Wound",
            "dataset_source": "co2wounds",
            "group_id": sha256(image_path),
            "mask_conversion": "confirmed_binary",
        })

    assign_grouped_split(records)

    for split in ("train", "validation", "test"):
        split_rows = [row for row in records if row["split"] == split]
        filename_split = "val" if split == "validation" else split
        write_csv(
            SPLIT_ROOT / f"segmentation_{filename_split}.csv",
            split_rows,
            ["image_path", "mask_path", "label", "dataset_source", "group_id", "mask_conversion", "split"],
        )
    return records


def main() -> int:
    classification = prepare_classification()
    segmentation = prepare_segmentation()
    print({
        "classification_records": len(classification),
        "segmentation_records": len(segmentation),
        "seed": SEED,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
