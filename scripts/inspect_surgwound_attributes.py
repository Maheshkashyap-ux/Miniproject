"""Inspect verified SurgWound multi-choice fields and generate a safe audit."""

from __future__ import annotations

import base64
import csv
import glob
import io
import json
from collections import Counter
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "surgwound"
OUTPUT_ROOT = PROJECT_ROOT / "reports"


def main() -> int:
    files = sorted(glob.glob(str(RAW_ROOT / "*question.json")))
    field_answers = Counter()
    field_counts = Counter()
    valid_images = 0
    invalid_images = 0
    identifiers = set()

    for file_name in files:
        rows = json.load(open(file_name, encoding="utf-8"))
        for row in rows:
            field = row.get("field")
            if field:
                field_counts[field] += 1
                field_answers[(field, str(row.get("answer", "")))] += 1
            for key in row:
                if any(word in key.lower() for word in ("patient", "wound", "observation", "date", "time")):
                    identifiers.add(key)
            image = row.get("image")
            if isinstance(image, str) and image:
                try:
                    image_object = Image.open(io.BytesIO(base64.b64decode(image, validate=True)))
                    image_object.load()
                    valid_images += 1
                except Exception:
                    invalid_images += 1

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    report = {
        "question_files": [Path(file_name).name for file_name in files],
        "valid_decoded_images": valid_images,
        "invalid_decoded_images": invalid_images,
        "field_counts": dict(sorted(field_counts.items())),
        "answer_counts_by_field": {
            field: dict(sorted({answer: count for (current_field, answer), count in field_answers.items() if current_field == field}.items()))
            for field in sorted(field_counts)
        },
        "identifier_keys_found": sorted(identifiers),
        "longitudinal_training_supported": False,
        "segmentation_supported": False,
        "safe_attribute_task": "Healing Status" in field_counts,
    }
    (OUTPUT_ROOT / "surgwound_attribute_audit.json").write_text(__import__("json").dumps(report, indent=2), encoding="utf-8")

    csv_path = OUTPUT_ROOT / "surgwound_healing_status.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "image_name", "answer", "dataset_source"])
        writer.writeheader()
        for file_name in files:
            for row in json.load(open(file_name, encoding="utf-8")):
                if row.get("field") == "Healing Status":
                    writer.writerow({
                        "id": row.get("id"),
                        "image_name": row.get("image_name"),
                        "answer": row.get("answer"),
                        "dataset_source": "surgwound",
                    })
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
