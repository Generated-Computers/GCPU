"""Small descriptive-statistics helpers."""
from collections import Counter


def mean(values):
    values = list(values)
    if not values:
        raise ValueError("mean() of empty data")
    return sum(values) / len(values)


def median(values):
    values = list(values)
    if not values:
        raise ValueError("median() of empty data")
    values = sorted(values)
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2


def mode(values):
    counts = Counter(values)
    if not counts:
        raise ValueError("mode() of empty data")
    best = max(counts.values())
    return min(v for v, c in counts.items() if c == best)
