"""Train the binary wound U-Net on verified Lower Limb and CO2 masks."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.torch_datasets import SegmentationDataset
from src.segmentation.loss_functions import DiceBCELoss
from src.segmentation.metrics import segmentation_metrics
from src.segmentation.unet import UNet

SPLIT_ROOT = PROJECT_ROOT / "data" / "splits"
OUTPUT_ROOT = PROJECT_ROOT / "reports" / "training" / "segmentation"
MODEL_ROOT = PROJECT_ROOT / "models" / "segmentation"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = SegmentationDataset(SPLIT_ROOT / "segmentation_train.csv", args.image_size, augment=True, seed=args.seed)
    val_set = SegmentationDataset(SPLIT_ROOT / "segmentation_val.csv", args.image_size)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = UNet(in_channels=3, out_channels=1, base_channels=8).to(device)
    criterion = DiceBCELoss(dice_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    history = {"train_loss": [], "val_loss": [], "val_dice": [], "val_iou": []}
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    best_path = MODEL_ROOT / "best_model.pth"

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for images, masks, _ in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)

        model.eval()
        val_loss = 0.0
        aggregate = {key: 0.0 for key in ("dice", "iou", "precision", "recall", "sensitivity", "specificity")}
        with torch.no_grad():
            for images, masks, _ in val_loader:
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                loss = criterion(logits, masks)
                val_loss += loss.item() * images.size(0)
                sample_metrics = segmentation_metrics(logits, masks)
                for key, value in sample_metrics.items():
                    aggregate[key] += value

        val_count = max(len(val_set), 1)
        train_loss /= max(len(train_set), 1)
        val_loss /= val_count
        for key in aggregate:
            aggregate[key] /= max(len(val_loader), 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_dice"].append(aggregate["dice"])
        history["val_iou"].append(aggregate["iou"])
        print(f"Epoch {epoch + 1}/{args.epochs} train_loss={train_loss:.6f} val_loss={val_loss:.6f} dice={aggregate['dice']:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch + 1, "val_loss": val_loss, "metrics": aggregate}, best_path)
        else:
            epochs_without_improvement += 1
        scheduler.step()
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    final_path = MODEL_ROOT / "final_model.pth"
    torch.save({"model_state": model.state_dict(), "history": history}, final_path)
    (OUTPUT_ROOT / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (OUTPUT_ROOT / "validation_metrics.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(history["val_dice"], label="Dice")
    axes[1].plot(history["val_iou"], label="IoU")
    axes[1].set_title("Segmentation validation")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "training_curves.png", dpi=150)
    plt.close(fig)
    print(json.dumps({"best_checkpoint": str(best_path), "final_checkpoint": str(final_path), "metrics": aggregate}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
