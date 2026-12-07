"""Optional SurgWound Healing Status attribute classifier stub and manifest validator."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    csv_path = PROJECT_ROOT / "reports" / "surgwound_healing_status.csv"
    if not csv_path.exists():
        print(json.dumps({"status": "blocked", "reason": "attribute manifest not generated"}))
        return 0

    with csv_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    labels = {}
    for row in rows:
        labels[row["answer"]] = labels.get(row["answer"], 0) + 1

    print(json.dumps({
        "status": "data_ready_for_separate_attribute_task",
        "record_count": len(rows),
        "class_counts": labels,
        "clinical_longitudinal_training": False,
        "segmentation_training": False,
        "model_training_started": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
