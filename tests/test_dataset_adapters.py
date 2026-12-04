from pathlib import Path

import numpy as np
from PIL import Image

from src.datasets.adapters import CO2WoundsAdapter, SurgWoundAdapter, get_adapter


def test_co2_mask_pairing_and_dimension_mismatch(tmp_path: Path):
    root = tmp_path / "co2wounds"
    (root / "JPEGImages").mkdir(parents=True)
    (root / "Mask").mkdir()
    Image.new("RGB", (64, 48), "red").save(root / "JPEGImages" / "wound1.jpg")
    Image.fromarray(np.zeros((48, 64), dtype=np.uint8)).save(root / "Mask" / "wound1_mask.png")

    inspection = CO2WoundsAdapter(root).discover()

    assert inspection.image_count == 1
    assert inspection.paired_mask_count == 1
    assert inspection.records[0].mask_path is not None
    assert inspection.records[0].image_path.endswith("wound1.jpg")


def test_co2_missing_and_unrelated_mask_is_reported(tmp_path: Path):
    root = tmp_path / "co2wounds"
    (root / "JPEGImages").mkdir(parents=True)
    (root / "Mask").mkdir()
    Image.new("RGB", (32, 32)).save(root / "JPEGImages" / "unknown.jpg")

    inspection = CO2WoundsAdapter(root).discover()

    assert inspection.image_count == 1
    assert inspection.paired_mask_count == 0
    assert inspection.missing_mask_count == 1
    assert any("Missing mask" in issue for issue in inspection.issues)


def test_surgwound_json_missing_image_reference_is_audit_issue(tmp_path: Path):
    root = tmp_path / "surgwound"
    root.mkdir()
    (root / "train_question.json").write_text(
        '[{"question": "Where is the wound?", "answer": "left side"}]',
        encoding="utf-8",
    )

    inspection = SurgWoundAdapter(root).discover()

    assert inspection.annotation_count == 1
    assert inspection.image_count == 0
    assert any("Missing image reference" in issue for issue in inspection.issues)


def test_adapter_factory_rejects_unknown_dataset(tmp_path: Path):
    try:
        get_adapter("unknown", tmp_path)
        raise AssertionError("Unknown dataset should fail")
    except ValueError as exc:
        assert "Unsupported dataset" in str(exc)
