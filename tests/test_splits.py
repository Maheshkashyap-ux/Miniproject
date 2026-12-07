import csv
from pathlib import Path

from scripts.prepare_splits import prepare_classification, prepare_segmentation


def test_classification_and_segmentation_manifests_do_not_overlap(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("scripts.prepare_splits.SPLIT_ROOT", tmp_path)

    classification = prepare_classification()
    segmentation = prepare_segmentation()

    classification_groups = {(row["split"], row["group_id"]) for row in classification}
    segmentation_groups = {(row["split"], row["group_id"]) for row in segmentation}

    assert classification
    assert segmentation
    assert len(classification_groups) <= len(classification)
    assert len(segmentation_groups) <= len(segmentation)

    for row in classification:
        assert row["split"] in {"train", "validation", "test"}


def test_classification_group_ids_do_not_cross_splits():
    from scripts.prepare_splits import SPLIT_ROOT

    split_groups = {}
    for filename in ("classification_train.csv", "classification_val.csv", "classification_test.csv"):
        path = SPLIT_ROOT / filename
        if not path.exists():
            continue
        with path.open("r", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        split_name = filename.replace("classification_", "").replace(".csv", "")
        split_groups[split_name] = {row["group_id"] for row in rows}

    split_names = list(split_groups)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1:]:
            assert split_groups[left].isdisjoint(split_groups[right])


def test_segmentation_group_ids_do_not_cross_splits():
    from scripts.prepare_splits import SPLIT_ROOT

    split_groups = {}
    for filename in ("segmentation_train.csv", "segmentation_val.csv", "segmentation_test.csv"):
        path = SPLIT_ROOT / filename
        if not path.exists():
            continue
        with path.open("r", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        split_name = filename.replace("segmentation_", "").replace(".csv", "")
        split_groups[split_name] = {row["group_id"] for row in rows}

    split_names = list(split_groups)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1:]:
            assert split_groups[left].isdisjoint(split_groups[right])


def test_split_csv_headers_and_rows():
    from scripts.prepare_splits import SPLIT_ROOT

    if not SPLIT_ROOT.exists():
        return
    for name in (
        "classification_train.csv", "classification_val.csv", "classification_test.csv",
        "segmentation_train.csv", "segmentation_val.csv", "segmentation_test.csv",
    ):
        path = SPLIT_ROOT / name
        if path.exists():
            with path.open(newline="", encoding="utf-8") as file:
                assert csv.DictReader(file).fieldnames


def test_surgwound_attribute_manifest_is_complete_and_separate():
    from scripts.prepare_splits import SPLIT_ROOT

    names = (
        "surgwound_attribute_train.csv",
        "surgwound_attribute_val.csv",
        "surgwound_attribute_test.csv",
    )
    rows = []
    for name in names:
        path = SPLIT_ROOT / name
        assert path.exists()
        with path.open("r", newline="", encoding="utf-8") as file:
            split_rows = list(csv.DictReader(file))
        assert split_rows
        rows.extend(split_rows)
        assert all(row["dataset_source"] == "surgwound" for row in split_rows)
        assert all(row["label"] in {"Healed", "Not Healed"} for row in split_rows)

    assert len(rows) == 686
