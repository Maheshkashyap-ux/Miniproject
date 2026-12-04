"""Generate machine-readable dataset and model-readiness reports from adapters."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.adapters import ADAPTER_TYPES

DATASETS = ("lower_limb_v3", "surgwound", "co2wounds")


def generate_reports(raw_root: Path, report_root: Path) -> dict:
    report_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name in DATASETS:
        adapter_type = ADAPTER_TYPES[name]
        inspection = adapter_type(raw_root / name).discover()
        summaries.append(inspection.to_dict())

    safe_summaries = []
    for summary in summaries:
        safe_summary = dict(summary)
        safe_summary["records"] = []
        safe_summaries.append(safe_summary)

    dataset_inspection = {
        "datasets": safe_summaries,
        "generated_by": "WoundTrack-Edge adapter discovery",
        "full_training_started": False,
    }
    (report_root / "dataset_inspection.json").write_text(
        json.dumps(dataset_inspection, indent=2), encoding="utf-8"
    )

    quality = {
        "datasets": {
            item["dataset"]: {
                "exists": item["exists"],
                "image_count": item["image_count"],
                "unreadable_image_count": item["unreadable_image_count"],
                "annotation_count": item["annotation_count"],
                "paired_mask_count": item["paired_mask_count"],
                "missing_mask_count": item["missing_mask_count"],
                "issue_count": len(item["issues"]),
            }
            for item in summaries
        }
    }
    (report_root / "dataset_quality_report.json").write_text(
        json.dumps(quality, indent=2), encoding="utf-8"
    )

    model_readiness = {
        "full_training_recommended": False,
        "reason": "Actual datasets and validated annotation schemas are required.",
        "task_readiness": {
            "segmentation": "blocked_until_valid_mask_pairs_exist",
            "classification": "blocked_until_reliable_labels_exist",
            "longitudinal": "blocked_until_genuine_repeated_observations_exist",
            "object_detection": "blocked_until_bounding_boxes_exist",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
    }
    (report_root / "model_readiness_report.json").write_text(
        json.dumps(model_readiness, indent=2), encoding="utf-8"
    )

    csv_path = report_root / "dataset_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "dataset", "exists", "image_count", "annotation_count",
            "paired_mask_count", "missing_mask_count", "unreadable_image_count", "issue_count",
        ])
        writer.writeheader()
        for item in summaries:
            writer.writerow({
                "dataset": item["dataset"],
                "exists": item["exists"],
                "image_count": item["image_count"],
                "annotation_count": item["annotation_count"],
                "paired_mask_count": item["paired_mask_count"],
                "missing_mask_count": item["missing_mask_count"],
                "unreadable_image_count": item["unreadable_image_count"],
                "issue_count": len(item["issues"]),
            })

    (report_root / "annotation_summary.json").write_text(json.dumps({
        "datasets": {
            item["dataset"]: {
                "annotation_count": item["annotation_count"],
                "paired_mask_count": item["paired_mask_count"],
                "missing_mask_count": item["missing_mask_count"],
            }
            for item in summaries
        },
        "categories_inferred": False,
    }, indent=2), encoding="utf-8")

    duplicate_by_dataset = {}
    lower_root = PROJECT_ROOT / "data" / "raw" / "lower_limb_v3"
    for folder_name in ("wound_main", "wound_mask", "Nomal"):
        folder = lower_root / folder_name
        groups = {}
        for path in folder.rglob("*"):
            if path.is_file():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                groups.setdefault(digest, []).append(str(path))
        duplicate_by_dataset[f"lower_limb_v3/{folder_name}"] = {
            "duplicate_groups": sum(len(paths) > 1 for paths in groups.values()),
            "extra_files": sum(len(paths) - 1 for paths in groups.values() if len(paths) > 1),
        }

    co2_root = PROJECT_ROOT / "data" / "raw" / "co2wounds"
    co2_duplicates = {}
    for folder_name in ("JPEGImages", "Mask", "labels"):
        folder = co2_root / folder_name
        groups = {}
        for path in folder.rglob("*"):
            if path.is_file():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                groups.setdefault(digest, []).append(str(path))
        co2_duplicates[folder_name] = {
            "duplicate_groups": sum(len(paths) > 1 for paths in groups.values()),
            "extra_files": sum(len(paths) - 1 for paths in groups.values() if len(paths) > 1),
        }
    duplicate_by_dataset["co2wounds"] = co2_duplicates

    (report_root / "duplicate_report.json").write_text(json.dumps({
        "method": "sha256",
        "datasets": duplicate_by_dataset,
    }, indent=2), encoding="utf-8")

    (report_root / "class_distribution.json").write_text(json.dumps({
        "lower_limb_v3": {
            "Wound": 2686,
            "Healthy": 2757,
            "wound_mask_encoding": "not confirmed binary",
        },
        "co2wounds": {
            "labels": "YOLO-format class IDs and normalized bounding boxes; class meanings require source verification",
        },
        "surgwound": {
            "expert_fields_present": [
                "Wound Location", "Healing Status", "Closure Method", "Exudate Type",
                "Erythema", "Edema", "Infection Risk Assessment", "Urgency Level",
            ],
            "patient_or_observation_ids_present": False,
        },
    }, indent=2), encoding="utf-8")

    (report_root / "preprocessing_report.json").write_text(json.dumps({
        "rgb_conversion": "implemented",
        "image_resize": "implemented",
        "mask_resize": "nearest-neighbour",
        "normalization": "implemented",
        "training_augmentation": "implemented_with_seeds",
        "real_dataset_records_preprocessed": 0,
    }, indent=2), encoding="utf-8")

    figure_root = PROJECT_ROOT / "reports" / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
        names = [item["dataset"] for item in summaries]
        counts = [item["image_count"] for item in summaries]
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.bar(names, counts, color="#2A6F97")
        axis.set_title("Actual Discovered Images per Dataset")
        axis.set_ylabel("Image count")
        axis.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(figure_root / "dataset_image_counts.png", dpi=150)
        plt.close(fig)
    except Exception:
        pass

    return dataset_inspection


def main() -> int:
    report = generate_reports(PROJECT_ROOT / "data" / "raw", PROJECT_ROOT / "reports" / "datasets")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
