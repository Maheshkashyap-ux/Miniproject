"""Adapters for WoundTrack Edge dataset sources."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError

IMAGE_SUFFIXES = {".bmp", ".dib", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


@dataclass
class DatasetRecord:
    dataset: str
    image_path: str
    annotation_path: str | None = None
    mask_path: str | None = None
    split: str | None = None
    patient_id: str | None = None
    observation_id: str | None = None
    observation_date: str | None = None
    category_label: str | None = None
    source_metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DatasetInspection:
    dataset: str
    root: str
    exists: bool
    records: list[DatasetRecord] = field(default_factory=list)
    image_count: int = 0
    unreadable_image_count: int = 0
    annotation_count: int = 0
    paired_mask_count: int = 0
    missing_mask_count: int = 0
    duplicate_record_count: int = 0
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["records"] = [record.to_dict() for record in self.records]
        return data


class DatasetAdapter(ABC):
    name = "unknown"

    def __init__(self, root: Path):
        self.root = root

    @abstractmethod
    def discover(self) -> DatasetInspection:
        raise NotImplementedError


def iter_image_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    excluded_directory_names = {"mask", "masks", "label", "labels", "annotations"}
    return sorted(
        path for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and not excluded_directory_names.intersection(part.lower() for part in path.relative_to(root).parts[:-1])
    )


def image_size(path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(path) as image:
            return image.size
    except (UnidentifiedImageError, OSError):
        return None


def _split_from_path(path: Path) -> str | None:
    lower_parts = {part.lower() for part in path.parts}
    for split in ("train", "training", "val", "validation", "test"):
        if split in lower_parts:
            if split in {"train", "training"}:
                return "train"
            if split in {"val", "validation"}:
                return "validation"
            return "test"
    return None


class LowerLimbV3Adapter(DatasetAdapter):
    name = "lower_limb_v3"

    def discover(self) -> DatasetInspection:
        inspection = DatasetInspection(self.name, str(self.root), self.root.exists())
        for path in iter_image_files(self.root):
            inspection.image_count += 1
            size = image_size(path)
            if size is None:
                inspection.unreadable_image_count += 1
                inspection.issues.append(f"Unreadable image: {path}")
            inspection.records.append(DatasetRecord(
                dataset=self.name,
                image_path=str(path),
                split=_split_from_path(path),
            ))
        inspection.annotation_count = sum(
            1 for path in self.root.rglob("*")
            if path.is_file() and path.suffix.lower() in {".json", ".xml", ".csv", ".txt", ".yaml", ".yml"}
        )
        return inspection


class EBISAdapter(DatasetAdapter):
    name = "ebis"

    def discover(self) -> DatasetInspection:
        inspection = DatasetInspection(self.name, str(self.root), self.root.exists())
        for path in iter_image_files(self.root):
            inspection.image_count += 1
            size = image_size(path)
            if size is None:
                inspection.unreadable_image_count += 1
                inspection.issues.append(f"Unreadable image: {path}")
            inspection.records.append(DatasetRecord(
                dataset=self.name,
                image_path=str(path),
                split=_split_from_path(path),
            ))
        inspection.annotation_count = sum(
            1 for path in self.root.rglob("*")
            if path.is_file() and path.suffix.lower() in {".json", ".xml", ".csv", ".txt", ".yaml", ".yml"}
        )
        return inspection


class SurgWoundAdapter(DatasetAdapter):
    name = "surgwound"

    def discover(self) -> DatasetInspection:
        inspection = DatasetInspection(self.name, str(self.root), self.root.exists())
        json_paths = sorted(path for path in self.root.rglob("*.json") if path.is_file())
        for path in json_paths:
            inspection.annotation_count += 1
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                inspection.issues.append(f"Invalid JSON {path}: {exc}")
                continue

            records = payload if isinstance(payload, list) else payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(records, list):
                inspection.issues.append(f"Unsupported JSON structure: {path}")
                continue

            split = _split_from_path(path)
            for index, record in enumerate(records):
                if not isinstance(record, dict):
                    inspection.issues.append(f"Unsupported record {index} in {path}")
                    continue
                image_reference = (
                    record.get("image")
                    or record.get("image_path")
                    or record.get("image_name")
                    or record.get("file_name")
                )
                if not image_reference:
                    inspection.issues.append(f"Missing image reference in {path} record {index}")
                    continue
                candidate = self.root / str(image_reference)
                if not candidate.is_absolute():
                    candidate = self.root / str(image_reference)
                if not candidate.exists():
                    matches = list(self.root.rglob(Path(str(image_reference)).name))
                    candidate = matches[0] if len(matches) == 1 else candidate
                if candidate.exists() and candidate.is_file():
                    inspection.image_count += 1
                    inspection.records.append(DatasetRecord(
                        dataset=self.name,
                        image_path=str(candidate),
                        annotation_path=str(path),
                        split=split,
                        category_label=record.get("answer") if isinstance(record.get("answer"), str) else None,
                        source_metadata={key: value for key, value in record.items() if key != image_reference},
                    ))
                else:
                    inspection.issues.append(f"Missing image reference: {image_reference} in {path}")
        return inspection


def stem_variants(path: Path) -> set[str]:
    name = path.stem.lower()
    variants = {name}
    for suffix in ("_mask", "-mask", "_label", "-label"):
        if name.endswith(suffix):
            variants.add(name[: -len(suffix)])
    return variants


class CO2WoundsAdapter(DatasetAdapter):
    name = "co2wounds"

    def discover(self) -> DatasetInspection:
        inspection = DatasetInspection(self.name, str(self.root), self.root.exists())
        images = iter_image_files(self.root)
        mask_paths = sorted(path for path in self.root.rglob("*") if path.is_file() and (
            "mask" in path.name.lower() or path.suffix.lower() in {".npy", ".npz"}
        ))

        mask_by_variant: dict[str, list[Path]] = {}
        for mask_path in mask_paths:
            for variant in stem_variants(mask_path):
                mask_by_variant.setdefault(variant, []).append(mask_path)

        for image_path in images:
            inspection.image_count += 1
            size = image_size(image_path)
            if size is None:
                inspection.unreadable_image_count += 1
                inspection.issues.append(f"Unreadable image: {image_path}")

            candidates = []
            for variant in stem_variants(image_path):
                candidates.extend(mask_by_variant.get(variant, []))
            unique_candidates = list(dict.fromkeys(candidates))

            if len(unique_candidates) == 1:
                mask_path = unique_candidates[0]
                mask_size = image_size(mask_path)
                if size is not None and mask_size is not None and size != mask_size:
                    inspection.issues.append(
                        f"Dimension mismatch: {image_path} {size} != {mask_path} {mask_size}"
                    )
                inspection.paired_mask_count += 1
                record = DatasetRecord(
                    dataset=self.name,
                    image_path=str(image_path),
                    mask_path=str(mask_path),
                    split=_split_from_path(image_path),
                )
            else:
                inspection.missing_mask_count += 1
                record = DatasetRecord(dataset=self.name, image_path=str(image_path), split=_split_from_path(image_path))
                if not unique_candidates:
                    inspection.issues.append(f"Missing mask: {image_path}")
                else:
                    inspection.issues.append(f"Ambiguous mask candidates: {image_path}")
            inspection.records.append(record)

        inspection.annotation_count = len(mask_paths)
        return inspection


ADAPTER_TYPES = {
    "lower_limb_v3": LowerLimbV3Adapter,
    "ebis": EBISAdapter,
    "surgwound": SurgWoundAdapter,
    "co2wounds": CO2WoundsAdapter,
}


def get_adapter(dataset_name: str, root: Path) -> DatasetAdapter:
    adapter_type = ADAPTER_TYPES.get(dataset_name)
    if adapter_type is None:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    return adapter_type(root)
