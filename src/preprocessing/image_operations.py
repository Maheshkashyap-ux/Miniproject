"""Reusable image and mask preprocessing operations."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return rgb


def resize_image(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def resize_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)


def normalize_image(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8:
        raise TypeError("Images must be uint8 before normalization")
    return image.astype(np.float32) / 255.0


def validate_mask(mask: np.ndarray) -> dict:
    if mask.ndim != 2:
        return {"valid": False, "reason": "Mask must be a single-channel 2D array"}
    unique = np.unique(mask)
    if unique.size == 0:
        return {"valid": False, "reason": "Mask is empty"}
    binary = np.array_equal(unique, np.unique(unique.clip(0, 1))) and set(unique.tolist()).issubset({0, 1})
    if not binary:
        normalized = np.unique(mask)
        if normalized.size <= 255:
            return {"valid": True, "binary": False, "classes": normalized.tolist(), "reason": "Multiclass mask detected"}
        return {"valid": False, "reason": "Mask contains unsupported value range"}
    return {"valid": True, "binary": True, "classes": [0, 1], "reason": "Binary mask"}


def image_mask_dimensions_match(image: np.ndarray, mask: np.ndarray) -> bool:
    return image.shape[:2] == mask.shape[:2]
