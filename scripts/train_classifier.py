"""Train the wound-versus-healthy ResNet-18 model."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.wound_classifier import WoundClassifier
from src.datasets.torch_datasets import ClassificationDataset
SPLIT_ROOT = PROJECT_ROOT / "data" / "splits"
OUTPUT_ROOT = PROJECT_ROOT / "reports" / "training" / "classification"
MODEL_ROOT = PROJECT_ROOT / "models" / "classification"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--allow-overwrite", action="store_true", help="Allow replacing existing best/final checkpoints")
    parser.add_argument("--resume-from", type=Path, default=None, help="Optional checkpoint to resume model weights from")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = ClassificationDataset(SPLIT_ROOT / "classification_train.csv")
    val_set = ClassificationDataset(SPLIT_ROOT / "classification_val.csv")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    train_labels = [1 if record["label"] == "Wound" else 0 for record in train_set.records]
    counts = np.bincount(train_labels, minlength=2)
    weights = torch.tensor([len(train_labels) / (2 * max(count, 1)) for count in counts], dtype=torch.float32, device=device)

    model = WoundClassifier(num_classes=2, pretrained=args.pretrained).to(device)
    if args.resume_from is not None:
        if not args.resume_from.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume_from}")
        resume_payload = torch.load(args.resume_from, map_location=device)
        model.load_state_dict(resume_payload["model_state"])
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    if not args.allow_overwrite:
        for checkpoint_name in ("best_model.pth", "final_model.pth"):
            checkpoint_path = MODEL_ROOT / checkpoint_name
            if checkpoint_path.exists():
                backup_path = MODEL_ROOT / f"baseline_{checkpoint_name}"
                if not backup_path.exists():
                    shutil.copy2(checkpoint_path, backup_path)
        print("Existing checkpoints preserved; Stage 8 training uses validation artifacts and will not replace baseline files")
    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    candidate_root = MODEL_ROOT / "stage8"
    candidate_root.mkdir(parents=True, exist_ok=True)
    best_path = (candidate_root / "best_model.pth") if not args.allow_overwrite else (MODEL_ROOT / "best_model.pth")

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_labels = []
        all_predictions = []
        all_probabilities = []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item() * labels.size(0)
                probabilities = torch.softmax(logits, dim=1)
                predictions = probabilities.argmax(1)
                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)
                all_labels.extend(labels.cpu().tolist())
                all_predictions.extend(predictions.cpu().tolist())
                all_probabilities.extend(probabilities[:, 1].cpu().tolist())

        train_loss /= max(len(train_set), 1)
        val_loss /= max(len(val_set), 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(correct / max(total, 1))
        history["val_accuracy"].append(val_correct / max(val_total, 1))
        print(f"Epoch {epoch + 1}/{args.epochs} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch + 1, "val_loss": val_loss}, best_path)
        else:
            epochs_without_improvement += 1
        scheduler.step()
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    candidate_root = MODEL_ROOT / "stage8"
    candidate_root.mkdir(parents=True, exist_ok=True)
    final_path = (candidate_root / "final_model.pth") if not args.allow_overwrite else (MODEL_ROOT / "final_model.pth")
    torch.save({"model_state": model.state_dict(), "history": history}, final_path)
    (OUTPUT_ROOT / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(history["train_accuracy"], label="Train")
    axes[1].plot(history["val_accuracy"], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "training_curves.png", dpi=150)
    plt.close(fig)

    precision, recall, f1, support = precision_recall_fscore_support(all_labels, all_predictions, labels=[0, 1], zero_division=0)
    auc = roc_auc_score(all_labels, all_probabilities) if len(set(all_labels)) > 1 else None
    metrics = {
        "validation_accuracy": history["val_accuracy"][-1],
        "validation_precision": precision.tolist(),
        "validation_recall": recall.tolist(),
        "validation_f1": f1.tolist(),
        "validation_support": support.tolist(),
        "validation_confusion_matrix": confusion_matrix(all_labels, all_predictions, labels=[0, 1]).tolist(),
        "validation_roc_auc": auc,
        "test_evaluated": False,
    }
    (OUTPUT_ROOT / "validation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"best_checkpoint": str(best_path), "final_checkpoint": str(final_path), "metrics": metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
