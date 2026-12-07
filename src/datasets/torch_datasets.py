"""PyTorch datasets for classification and segmentation manifests."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class ClassificationDataset(Dataset):
    def __init__(self, manifest_path: str | Path, image_size: int = 224):
        self.image_size = image_size
        with Path(manifest_path).open("r", newline="", encoding="utf-8") as file:
            self.records = list(csv.DictReader(file))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        image = Image.open(record["image_path"]).convert("RGB")
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        label = 1 if record["label"] == "Wound" else 0
        return tensor, torch.tensor(label, dtype=torch.long)


class SegmentationDataset(Dataset):
    def __init__(self, manifest_path: str | Path, image_size: int = 256, augment: bool = False, seed: int = 42):
        self.image_size = image_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        with Path(manifest_path).open("r", newline="", encoding="utf-8") as file:
            self.records = list(csv.DictReader(file))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        record = self.records[index]
        image = Image.open(record["image_path"]).convert("RGB")
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)

        mask = Image.open(record["mask_path"]).convert("L")
        mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
        mask_array = np.asarray(mask, dtype=np.uint8)

        if record.get("mask_conversion") == "grayscale_threshold_127":
            mask_array = (mask_array >= 127).astype(np.uint8)
        else:
            mask_array = (mask_array >= 127).astype(np.uint8)

        if self.augment:
            if self.rng.random() < 0.5:
                mask_array = np.flip(mask_array, axis=1).copy()
                image_array = np.asarray(image, dtype=np.float32)
                image_array = np.flip(image_array, axis=1).copy()
            else:
                image_array = np.asarray(image, dtype=np.float32)
            if self.rng.random() < 0.5:
                mask_array = np.flip(mask_array, axis=0).copy()
                image_array = np.flip(image_array, axis=0).copy()
            if self.rng.random() < 0.25:
                factor = float(self.rng.uniform(0.85, 1.15))
                image_array = np.clip(image_array * factor, 0, 255)
        else:
            image_array = np.asarray(image, dtype=np.float32)

        image_array = image_array / 255.0
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0).float()
        return image_tensor, mask_tensor, record["dataset_source"]
