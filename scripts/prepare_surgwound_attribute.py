"""Prepare a fixed-seed manifest for the verified SurgWound Healing Status attribute task."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "surgwound"
SPLIT_ROOT = PROJECT_ROOT / "data" / "splits"
REPORT_ROOT = PROJECT_ROOT / "reports"
SEED = 42


def prepare_surgwound_attribute(seed: int = SEED) -> list[dict]:
    question_records = {}
    for path in sorted(RAW_ROOT.glob("*question.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for record in payload:
            if record.get("field") == "Healing Status" and record.get("image_name"):
                question_records[record["image_name"]] = record

    existing_csv = REPORT_ROOT / "surgwound_healing_status.csv"
    if not existing_csv.exists():
        raise FileNotFoundError(existing_csv)

    with existing_csv.open("r", newline="", encoding="utf-8") as file:
        label_rows = list(csv.DictReader(file))

    records = []
    seen = set()
    for row in label_rows:
        image_name = row["image_name"]
        if image_name in seen:
            continue
        seen.add(image_name)
        question = question_records.get(image_name)
        if question is None:
            continue
        records.append({
            "image_name": image_name,
            "image_data": question.get("image", ""),
            "label": row["answer"],
            "dataset_source": "surgwound",
            "group_id": f"surgwound-{image_name}",
        })

    rng = random.Random(seed)
    rng.shuffle(records)
    train_end = int(len(records) * 0.70)
    val_end = int(len(records) * 0.85)
    for index, record in enumerate(records):
        record["split"] = "train" if index < train_end else "validation" if index < val_end else "test"

    SPLIT_ROOT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        split_rows = [record for record in records if record["split"] == split]
        filename = "val" if split == "validation" else split
        path = SPLIT_ROOT / f"surgwound_attribute_{filename}.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["image_name", "label", "dataset_source", "group_id", "split"])
            writer.writeheader()
            for record in split_rows:
                writer.writerow({key: record[key] for key in writer.fieldnames})

    audit = {
        "task": "SurgWound Healing Status attribute",
        "status": "MANIFEST_PREPARED",
        "seed": seed,
        "record_count": len(records),
        "train_count": sum(record["split"] == "train" for record in records),
        "validation_count": sum(record["split"] == "validation" for record in records),
        "test_count": sum(record["split"] == "test" for record in records),
        "patient_or_wound_level_split": False,
        "segmentation": False,
        "longitudinal": False,
    }
    (REPORT_ROOT / "stage8_surgwound_attribute_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return records


if __name__ == "__main__":
    prepare_surgwound_attribute()
