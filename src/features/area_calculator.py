"""Pixel-area measurement for validated binary segmentation masks."""

import numpy as np


def calculate_wound_area_pixels(mask: np.ndarray) -> int:
    if mask.ndim != 2:
        raise ValueError("Mask must be a single-channel 2D array")
    binary = np.asarray(mask)
    foreground = (binary > 0)
    return int(np.count_nonzero(foreground))


def calculate_area_reduction(baseline_pixels: float, current_pixels: float) -> float:
    if baseline_pixels <= 0:
        raise ValueError("Baseline area must be greater than zero")
    return ((baseline_pixels - current_pixels) / baseline_pixels) * 100.0
