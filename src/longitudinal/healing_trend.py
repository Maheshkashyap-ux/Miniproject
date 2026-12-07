"""Computational wound area trajectory functions. No clinical diagnosis."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AreaChange:
    baseline_area_pixels: float
    current_area_pixels: float
    absolute_change_pixels: float
    consecutive_change_pixels: float | None
    area_reduction_percent: float
    consecutive_change_percent: float | None


def calculate_area_reduction(baseline_area: float, current_area: float) -> float:
    if baseline_area <= 0:
        raise ValueError("Baseline wound area must be greater than zero")
    return ((baseline_area - current_area) / baseline_area) * 100.0


def calculate_observation_changes(areas: list[float]) -> list[dict]:
    if not areas:
        return []
    baseline = areas[0]
    if baseline <= 0:
        raise ValueError("Baseline wound area must be greater than zero")

    changes = []
    for index, area in enumerate(areas):
        consecutive_change = None if index == 0 else area - areas[index - 1]
        if index == 0 or areas[index - 1] <= 0:
            consecutive_percent = None
        else:
            consecutive_percent = ((areas[index - 1] - area) / areas[index - 1]) * 100.0
        changes.append({
            "observation_index": index,
            "area_pixels": area,
            "absolute_change_from_baseline": area - baseline,
            "area_reduction_percent": ((baseline - area) / baseline) * 100.0,
            "consecutive_change_pixels": consecutive_change,
            "consecutive_change_percent": consecutive_percent,
        })
    return changes
