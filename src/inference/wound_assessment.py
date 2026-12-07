"""Inference pipeline for wound classification and segmentation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.classification.wound_classifier import WoundClassifier
from src.segmentation.unet import UNet


class WoundAssessmentService:
    def __init__(
        self,
        classification_checkpoint: str | Path | None = None,
        segmentation_checkpoint: str | Path | None = None,
        device: str | None = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.classifier = WoundClassifier(num_classes=2, pretrained=False).to(self.device)
        self.segmenter = UNet(in_channels=3, out_channels=1, base_channels=16).to(self.device)

        self.classifier_loaded = False
        self.segmenter_loaded = False
        self._load_checkpoint(self.classifier, classification_checkpoint)
        self._load_checkpoint(self.segmenter, segmentation_checkpoint)

    def _load_checkpoint(self, model: torch.nn.Module, checkpoint: str | Path | None) -> None:
        if checkpoint is None:
            return
        path = Path(checkpoint)
        if not path.exists():
            return
        payload = torch.load(path, map_location=self.device)
        model.load_state_dict(payload["model_state"])
        model.eval()
        if isinstance(model, WoundClassifier):
            self.classifier_loaded = True
        else:
            self.segmenter_loaded = True

    def assess(self, image_path: str | Path) -> dict:
        path = Path(image_path)
        if not path.is_file():
            raise ValueError("Image file does not exist")

        with Image.open(path) as source:
            rgb = source.convert("RGB")
            width, height = rgb.size

        if width < 32 or height < 32:
            raise ValueError("Image is too small for reliable assessment")

        result = {
            "assessment_timestamp": datetime.now().isoformat(),
            "image_quality_status": "acceptable" if min(width, height) >= 128 else "low_resolution",
            "model_version": "stage3-untrained-checkpoints",
            "wound_presence_prediction": None,
            "classification_confidence": None,
            "segmentation_mask": None,
            "wound_area_pixels": None,
            "warnings": [],
        }

        if not self.classifier_loaded:
            result["warnings"].append("Classification checkpoint unavailable; no prediction returned")
        else:
            resized = rgb.resize((224, 224), Image.Resampling.BILINEAR)
            array = np.asarray(resized, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self.device)
            with torch.no_grad():
                probabilities = torch.softmax(self.classifier(tensor), dim=1)[0]
            wound_probability = float(probabilities[1].item())
            result["wound_presence_prediction"] = "Wound" if wound_probability >= 0.5 else "Healthy"
            result["classification_confidence"] = wound_probability if wound_probability >= 0.5 else float(probabilities[0].item())

        if not self.segmenter_loaded:
            result["warnings"].append("Segmentation checkpoint unavailable; no mask returned")
        else:
            resized = rgb.resize((256, 256), Image.Resampling.BILINEAR)
            array = np.asarray(resized, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.segmenter(tensor)
            mask = (torch.sigmoid(logits)[0, 0] >= 0.5).cpu().numpy().astype(np.uint8)
            mask_full = np.asarray(
                Image.fromarray(mask * 255).resize((width, height), Image.Resampling.NEAREST),
                dtype=np.uint8,
            )
            result["segmentation_mask"] = mask_full
            result["wound_area_pixels"] = int(np.count_nonzero(mask_full))

        result["warnings"].append("Image-derived monitoring output is not a clinical diagnosis")
        return result
