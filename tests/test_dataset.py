from pathlib import Path

from PIL import Image

from scripts.inspect_datasets import inspect_dataset
from src.data.annotation_parser import detect_annotation_format
from src.data.dataset_statistics import dimension_distribution
from src.data.dataset_validator import (
    find_filename_mismatches,
    summarize_duplicate_groups,
    validate_dataset_summary,
)


def test_missing_dataset_warns_but_does_not_error(tmp_path: Path):
    summary = inspect_dataset(tmp_path, "lower_limb_v3")

    result = validate_dataset_summary(summary)

    assert result.is_valid
    assert summary["image_count"] == 0
    assert any("no recognized image" in warning for warning in result.warnings)


def test_image_dimensions_duplicates_and_formats_are_detected(tmp_path: Path):
    first = tmp_path / "lower_limb_v3"
    first.mkdir()
    Image.new("RGB", (64, 48)).save(first / "wound.jpg")
    Image.new("RGB", (64, 48)).save(first / "duplicate.jpg")

    summary = inspect_dataset(tmp_path, "lower_limb_v3")

    assert summary["image_count"] == 2
    assert summary["dimensions"] == {"64x48": 2}
    assert summary["duplicate_image_groups"] == 1
    assert summary["labelled_segmentation_count"] == 0


def test_unreadable_image_is_not_treated_as_annotation(tmp_path: Path):
    dataset_root = tmp_path / "co2wounds"
    dataset_root.mkdir()
    (dataset_root / "broken.jpg").write_bytes(b"not an image")

    summary = inspect_dataset(tmp_path, "co2wounds")

    assert summary["image_count"] == 1
    assert summary["unreadable_image_count"] == 1
    assert summary["unlabelled_segmentation_count"] == 1


def test_annotation_format_detection_uses_file_suffix():
    assert detect_annotation_format(Path("labels.json")) == "json"
    assert detect_annotation_format(Path("mask.png")) == "possible_mask_image"


def test_filename_mismatch_helper_and_duplicate_groups():
    mismatches = find_filename_mismatches(["a", "b"], ["a"])
    assert mismatches == ["b"]

    duplicate_count, details = summarize_duplicate_groups({
        "abc123": ["a.jpg", "b.jpg"],
        "def456": ["c.jpg"],
    })
    assert duplicate_count == 1
    assert len(details) == 1


def test_dimension_distribution():
    assert dimension_distribution([(512, 512), (512, 512), (640, 480)]) == {
        "512x512": 2,
        "640x480": 1,
    }
