import numpy as np

from src.features.area_calculator import calculate_area_reduction, calculate_wound_area_pixels


def test_wound_area_count():
    mask = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    assert calculate_wound_area_pixels(mask) == 2


def test_mask_must_be_two_dimensional():
    import pytest
    with pytest.raises(ValueError):
        calculate_wound_area_pixels(np.zeros((2, 2, 3), dtype=np.uint8))


def test_area_reduction():
    assert calculate_area_reduction(1000, 650) == 35.0
