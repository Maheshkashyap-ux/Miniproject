"""Validation rules for dataset inspection results."""

from collections import Counter
from typing import Iterable


class DatasetValidationResult:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def add_error(self, message: str) -> None:
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)

    @property
    def is_valid(self) -> bool:
        return not self.errors


def validate_dataset_summary(summary: dict) -> DatasetValidationResult:
    """Validate an inspected dataset summary without inventing missing facts."""
    result = DatasetValidationResult()

    if not summary.get("name"):
        result.add_error("Dataset name is missing")
    if summary.get("exists") is False:
        result.add_warning("Dataset root does not exist")

    image_count = int(summary.get("image_count", 0))
    if image_count == 0:
        result.add_warning("Dataset contains no recognized image files")

    if summary.get("labelled_segmentation_count", 0) > image_count:
        result.add_error("Labelled segmentation count exceeds image count")

    duplicate_count = int(summary.get("duplicate_images", 0))
    if duplicate_count > 0:
        result.add_warning(f"Found {duplicate_count} duplicate image groups")

    return result


def find_filename_mismatches(image_stems: Iterable[str], mask_stems: Iterable[str]) -> list[str]:
    """Identify image stems that lack a same-stem mask candidate."""
    mask_set = set(mask_stems)
    return sorted(set(image_stems).difference(mask_set))


def summarize_duplicate_groups(hash_groups: dict[str, list[str]]) -> tuple[int, list[str]]:
    """Return duplicate group count and readable file names."""
    duplicate_groups = {digest: paths for digest, paths in hash_groups.items() if len(paths) > 1}
    duplicates = [f"{digest[:12]}: {', '.join(paths)}" for digest, paths in duplicate_groups.items()]
    return len(duplicate_groups), duplicates
