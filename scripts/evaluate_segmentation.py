"""Evaluate the binary segmentation checkpoint on the untouched test split."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.torch_datasets import SegmentationDataset
from src.segmentation.metrics import segmentation_metrics
from src.segmentation.unet import UNet


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint) if args.checkpoint is not None else PROJECT_ROOT / "models" / "segmentation" / "best_model.pth"
    if not checkpoint.is_absolute():
        checkpoint = PROJECT_ROOT / checkpoint
    if not checkpoint.exists():
        print(json.dumps({"status": "blocked", "reason": "checkpoint not found", "checkpoint": str(checkpoint)}))
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_channels=3, out_channels=1, base_channels=8).to(device)
    payload = torch.load(checkpoint, map_location=device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    test_set = SegmentationDataset(PROJECT_ROOT / "data" / "splits" / "segmentation_test.csv", 128)
    aggregate = defaultdict(float)
    source_aggregate = defaultdict(lambda: defaultdict(float))
    source_counts = defaultdict(int)
    pixel_totals = {
        "true_positive": 0,
        "true_negative": 0,
        "false_positive": 0,
        "false_negative": 0,
    }
    source_pixel_totals = defaultdict(lambda: defaultdict(int))

    with torch.no_grad():
        for index in range(len(test_set)):
            image, mask, source = test_set[index]
            logits = model(image.unsqueeze(0).to(device))
            record_metrics = segmentation_metrics(logits.cpu(), mask.unsqueeze(0).cpu())
            probability = torch.sigmoid(logits.cpu())
            predicted = (probability >= 0.5).to(torch.uint8).reshape(-1)
            target = (mask.unsqueeze(0).cpu() >= 0.5).to(torch.uint8).reshape(-1)
            pixel_counts = {
                "true_positive": int(((predicted == 1) & (target == 1)).sum().item()),
                "true_negative": int(((predicted == 0) & (target == 0)).sum().item()),
                "false_positive": int(((predicted == 1) & (target == 0)).sum().item()),
                "false_negative": int(((predicted == 0) & (target == 1)).sum().item()),
            }
            for key, value in record_metrics.items():
                aggregate[key] += value
                source_aggregate[source][key] += value
            for key, value in pixel_counts.items():
                pixel_totals[key] += value
                source_pixel_totals[source][key] += value
            source_counts[source] += 1

    overall_count = max(len(test_set), 1)
    for key in aggregate:
        aggregate[key] /= overall_count
    smooth = 1e-7
    pixel_dice = (2 * pixel_totals["true_positive"] + smooth) / (
        2 * pixel_totals["true_positive"]
        + pixel_totals["false_positive"]
        + pixel_totals["false_negative"]
        + smooth
    )
    pixel_iou = (pixel_totals["true_positive"] + smooth) / (
        pixel_totals["true_positive"]
        + pixel_totals["false_positive"]
        + pixel_totals["false_negative"]
        + smooth
    )
    pixel_precision = (pixel_totals["true_positive"] + smooth) / (
        pixel_totals["true_positive"] + pixel_totals["false_positive"] + smooth
    )
    pixel_recall = (pixel_totals["true_positive"] + smooth) / (
        pixel_totals["true_positive"] + pixel_totals["false_negative"] + smooth
    )

    by_source = {}
    for source, count in source_counts.items():
        totals = source_pixel_totals[source]
        source_dice = (2 * totals["true_positive"] + smooth) / (
            2 * totals["true_positive"] + totals["false_positive"] + totals["false_negative"] + smooth
        )
        source_iou = (totals["true_positive"] + smooth) / (
            totals["true_positive"] + totals["false_positive"] + totals["false_negative"] + smooth
        )
        source_precision = (totals["true_positive"] + smooth) / (
            totals["true_positive"] + totals["false_positive"] + smooth
        )
        source_recall = (totals["true_positive"] + smooth) / (
            totals["true_positive"] + totals["false_negative"] + smooth
        )
        by_source[source] = {
            "test_record_count": count,
            **{
                key: value / max(count, 1)
                for key, value in source_aggregate[source].items()
            },
            "pixel_dice": source_dice,
            "pixel_iou": source_iou,
            "pixel_precision": source_precision,
            "pixel_recall": source_recall,
        }

    metrics = {
        "test_record_count": len(test_set),
        "threshold": 0.5,
        "overall": dict(aggregate),
        "pixel_aggregate": {
            "dice": pixel_dice,
            "iou": pixel_iou,
            "precision": pixel_precision,
            "recall": pixel_recall,
        },
        "by_source": by_source,
    }
    output = Path(args.output) if args.output is not None else PROJECT_ROOT / "reports" / "model_evaluation"
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    (output / "segmentation_test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
