"""Training-only image/mask augmentation helpers."""

import cv2
import numpy as np


def augment_training_pair(image: np.ndarray, mask: np.ndarray, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Apply deterministic geometric transforms consistently to RGB and mask."""
    rng = np.random.default_rng(seed)
    augmented_image = image.copy()
    augmented_mask = mask.copy()

    if rng.random() < 0.5:
        augmented_image = cv2.flip(augmented_image, 1)
        augmented_mask = cv2.flip(augmented_mask, 1)
    if rng.random() < 0.5:
        augmented_image = cv2.flip(augmented_image, 0)
        augmented_mask = cv2.flip(augmented_mask, 0)

    return augmented_image, augmented_mask
