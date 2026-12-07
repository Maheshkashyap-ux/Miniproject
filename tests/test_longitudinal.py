import pytest

from src.longitudinal.healing_trend import calculate_area_reduction, calculate_observation_changes


def test_area_reduction_calculation():
    assert calculate_area_reduction(1000, 650) == pytest.approx(35.0)


def test_consecutive_and_baseline_changes():
    changes = calculate_observation_changes([1000, 850, 650])

    assert changes[0]["area_reduction_percent"] == 0.0
    assert changes[1]["consecutive_change_pixels"] == -150
    assert changes[2]["area_reduction_percent"] == pytest.approx(35.0)


def test_zero_baseline_is_rejected():
    with pytest.raises(ValueError):
        calculate_area_reduction(0, 100)


def test_zero_previous_area_has_no_consecutive_percentage():
    changes = calculate_observation_changes([1000, 0, 650])

    assert changes[1]["consecutive_change_percent"] == pytest.approx(100.0)
    assert changes[2]["consecutive_change_percent"] is None
