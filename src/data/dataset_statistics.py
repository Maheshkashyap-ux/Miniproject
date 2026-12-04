"""Statistical inspection helpers for raw datasets."""

from collections import Counter
from typing import Iterable


def dimension_distribution(dimensions: Iterable[tuple[int, int]]) -> dict[str, int]:
    counter = Counter(dimensions)
    return {f"{width}x{height}": count for (width, height), count in sorted(counter.items())}


def format_distribution(values: Iterable[str]) -> dict[str, int]:
    counter = Counter(values)
    return dict(sorted(counter.items()))
