"""Helpers for ordered wound observation histories."""

from __future__ import annotations

from datetime import datetime


def sort_observations(observations: list[dict]) -> list[dict]:
    return sorted(observations, key=lambda item: item["observed_at"])


def get_area_history(observations: list[dict]) -> list[tuple[datetime, float]]:
    ordered = sort_observations(observations)
    return [(item["observed_at"], float(item["area_pixels"])) for item in ordered]
