"""Evaluate the wound-versus-healthy checkpoint on the untouched test split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.wound_classifier import WoundClassifier
from src.datasets.torch_datasets import ClassificationDataset


def main() -> int:
    checkpoint = PROJECT_ROOT / "models" / "classification" / "best_model.pth"
    if not checkpoint.exists():
        print(json.dumps({"status": "blocked", "reason": "checkpoint not found", "checkpoint": str(checkpoint)}))
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WoundClassifier(num_classes=2, pretrained=False).to(device)
    payload = torch.load(checkpoint, map_location=device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    test_set = ClassificationDataset(PROJECT_ROOT / "data" / "splits" / "classification_test.csv")
    loader = DataLoader(test_set, batch_size=16, shuffle=False, num_workers=0)
    labels = []
    predictions = []
    probabilities = []
    with torch.no_grad():
        for images, targets in loader:
            logits = model(images.to(device))
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(1).cpu().tolist()
            labels.extend(targets.tolist())
            predictions.extend(preds)
            probabilities.extend(probs[:, 1].cpu().tolist())

    precision, recall, f1, support = precision_recall_fscore_support(labels, predictions, labels=[0, 1], zero_division=0)
    auc = roc_auc_score(labels, probabilities) if len(set(labels)) > 1 else None
    metrics = {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "support_per_class": support.tolist(),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "roc_auc": auc,
        "test_record_count": len(labels),
    }
    output = PROJECT_ROOT / "reports" / "model_evaluation"
    output.mkdir(parents=True, exist_ok=True)
    (output / "classification_test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
