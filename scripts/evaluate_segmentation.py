"""Evaluate the binary segmentation checkpoint on the untouched test split."""

from __future__ import annotations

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
    checkpoint = PROJECT_ROOT / "models" / "segmentation" / "best_model.pth"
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

    with torch.no_grad():
        for index in range(len(test_set)):
            image, mask, source = test_set[index]
            logits = model(image.unsqueeze(0).to(device))
            record_metrics = segmentation_metrics(logits.cpu(), mask.unsqueeze(0).cpu())
            for key, value in record_metrics.items():
                aggregate[key] += value
                source_aggregate[source][key] += value
            source_counts[source] += 1

    overall_count = max(len(test_set), 1)
    for key in aggregate:
        aggregate[key] /= overall_count
    by_source = {}
    for source, count in source_counts.items():
        by_source[source] = {
            key: value / max(count, 1)
            for key, value in source_aggregate[source].items()
        }

    metrics = {
        "test_record_count": len(test_set),
        "overall": dict(aggregate),
        "by_source": by_source,
    }
    output = PROJECT_ROOT / "reports" / "model_evaluation"
    output.mkdir(parents=True, exist_ok=True)
    (output / "segmentation_test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
