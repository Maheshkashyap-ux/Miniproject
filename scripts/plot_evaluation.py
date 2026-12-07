"""Generate safe evaluation plots from existing JSON metric files."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "reports" / "model_evaluation"


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    classification_path = OUTPUT_ROOT / "classification_test_metrics.json"
    if classification_path.exists():
        metrics = json.loads(classification_path.read_text(encoding="utf-8"))
        matrix = metrics["confusion_matrix"]
        fig, axis = plt.subplots(figsize=(5, 4))
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_xticks([0, 1], ["Healthy", "Wound"])
        axis.set_yticks([0, 1], ["Healthy", "Wound"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        for row in range(2):
            for column in range(2):
                axis.text(column, row, str(matrix[row][column]), ha="center", va="center")
        fig.colorbar(image, ax=axis)
        fig.tight_layout()
        fig.savefig(OUTPUT_ROOT / "classification_confusion_matrix.png", dpi=150)
        plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
