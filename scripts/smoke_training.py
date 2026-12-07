"""CPU smoke test for classification and segmentation forward/loss/checkpoint paths."""

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.wound_classifier import WoundClassifier
from src.segmentation.loss_functions import DiceBCELoss
from src.segmentation.unet import UNet


def main() -> int:
    checkpoint_root = Path("models") / "smoke"
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    seg = UNet(in_channels=3, out_channels=1, base_channels=8)
    seg_images = torch.zeros(2, 3, 128, 128)
    seg_masks = torch.zeros(2, 1, 128, 128)
    seg_logits = seg(seg_images)
    seg_loss = DiceBCELoss()(seg_logits, seg_masks)
    torch.save(seg.state_dict(), checkpoint_root / "unet_smoke.pth")

    cls = WoundClassifier(num_classes=2, pretrained=False)
    cls_logits = cls(torch.zeros(2, 3, 224, 224))
    cls_loss = torch.nn.CrossEntropyLoss()(cls_logits, torch.tensor([0, 1]))
    torch.save(cls.state_dict(), checkpoint_root / "resnet_smoke.pth")

    print({
        "segmentation_output": list(seg_logits.shape),
        "segmentation_loss": float(seg_loss.item()),
        "classification_output": list(cls_logits.shape),
        "classification_loss": float(cls_loss.item()),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
