"""Generate original/ground-truth/prediction/overlay comparison plots."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.torch_datasets import SegmentationDataset
from src.segmentation.unet import UNet


def main() -> int:
    checkpoint = PROJECT_ROOT / "models" / "segmentation" / "best_model.pth"
    output = PROJECT_ROOT / "reports" / "segmentation_comparisons"
    output.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        print("Segmentation comparison generation blocked: checkpoint not found")
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_channels=3, out_channels=1, base_channels=8).to(device)
    payload = torch.load(checkpoint, map_location=device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    test_set = SegmentationDataset(PROJECT_ROOT / "data" / "splits" / "segmentation_test.csv", 128)
    figure, axes = plt.subplots(2, 4, figsize=(16, 8))
    for index in range(min(2, len(test_set))):
        image, ground_truth, source = test_set[index]
        with torch.no_grad():
            predicted = torch.sigmoid(model(image.unsqueeze(0).to(device))[0, 0]).cpu().numpy() >= 0.5
        original = (image.permute(1, 2, 0).numpy() * 255).astype("uint8")
        truth = ground_truth[0].numpy()
        overlay = original.copy()
        overlay[predicted] = (0.55 * overlay[predicted] + 0.45 * np.array([220, 80, 80])).astype("uint8")
        axes[index, 0].imshow(original)
        axes[index, 0].set_title(f"Original ({source})")
        axes[index, 1].imshow(truth, cmap="gray")
        axes[index, 1].set_title("Ground truth")
        axes[index, 2].imshow(predicted, cmap="gray")
        axes[index, 2].set_title("Prediction")
        axes[index, 3].imshow(overlay)
        axes[index, 3].set_title("Overlay")
        for axis in axes[index]:
            axis.axis("off")
    figure.tight_layout()
    figure.savefig(output / "segmentation_comparisons.png", dpi=150)
    plt.close(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
