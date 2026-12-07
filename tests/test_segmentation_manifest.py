import csv

from scripts.prepare_splits import SPLIT_ROOT, prepare_segmentation


def test_segmentation_manifest_includes_lower_limb_and_co2():
    records = prepare_segmentation()

    sources = {row["dataset_source"] for row in records}
    lower_count = sum(row["dataset_source"] == "lower_limb_v3" for row in records)
    co2_count = sum(row["dataset_source"] == "co2wounds" for row in records)

    assert sources == {"lower_limb_v3", "co2wounds"}
    assert lower_count == 2508
    assert co2_count == 52
    assert len(records) == 2560


def test_segmentation_split_group_overlap():
    for filename in ("segmentation_train.csv", "segmentation_val.csv", "segmentation_test.csv"):
        path = SPLIT_ROOT / filename
        if not path.exists():
            continue
        with path.open("r", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        assert all(row["dataset_source"] in {"lower_limb_v3", "co2wounds"} for row in rows)
