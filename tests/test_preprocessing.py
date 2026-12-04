import numpy as np

from src.preprocessing.augmentation import augment_training_pair
from src.preprocessing.image_operations import (
    image_mask_dimensions_match,
    normalize_image,
    resize_image,
    resize_mask,
    validate_mask,
)


def test_resize_and_normalization_dimensions():
    image = np.zeros((32, 48, 3), dtype=np.uint8)

    resized = resize_image(image, (64, 64))
    normalized = normalize_image(resized)

    assert resized.shape == (64, 64, 3)
    assert normalized.dtype == np.float32
    assert normalized.min() == 0.0
    assert normalized.max() == 0.0


def test_mask_resize_uses_nearest_and_matches_binary_shape():
    mask = np.array([[0, 1], [1, 0]], dtype=np.uint8)

    resized = resize_mask(mask, (4, 4))

    assert resized.shape == (4, 4)
    assert set(np.unique(resized).tolist()).issubset({0, 1})


def test_validate_binary_and_multiclass_masks():
    binary = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    multiclass = np.array([[0, 1], [2, 0]], dtype=np.uint8)

    assert validate_mask(binary)["binary"] is True
    assert validate_mask(multiclass)["binary"] is False
    assert validate_mask(np.array([0, 1]))["valid"] is False


def test_image_mask_dimension_check_and_augmentation():
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    mask = np.ones((16, 16), dtype=np.uint8)

    assert image_mask_dimensions_match(image, mask)

    augmented_image, augmented_mask = augment_training_pair(image, mask, seed=42)
    assert augmented_image.shape == image.shape
    assert augmented_mask.shape == mask.shape
