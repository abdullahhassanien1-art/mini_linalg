"""CPU and GPU implementations of the three assignment metrics."""

from __future__ import annotations

import numpy as np

METRICS = ("mean_abs", "max_abs", "relative_euclidean")


def _check_pair(a, b) -> None:
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("a and b must be one-dimensional arrays")
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape")
    if a.size == 0:
        raise ValueError("a and b must not be empty")


def numpy_metric(name: str, a: np.ndarray, b: np.ndarray):
    """Compute one metric with NumPy, preserving the input precision."""
    _check_pair(a, b)
    if name == "mean_abs":
        return np.mean(np.abs(a - b))
    if name == "max_abs":
        return np.max(np.abs(a - b))
    if name == "relative_euclidean":
        numerator = np.sqrt(np.sum((a - b) ** 2))
        denominator = np.sqrt(np.sum(a**2))
        return numerator / denominator
    raise ValueError(f"unknown metric: {name}")


def numpy_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Return all metrics with NumPy."""
    return {name: float(numpy_metric(name, a, b)) for name in METRICS}


def cupy_metric(name: str, a, b, cp):
    """Compute one metric with CuPy; the returned value remains on the GPU."""
    _check_pair(a, b)
    if name == "mean_abs":
        return cp.mean(cp.abs(a - b))
    if name == "max_abs":
        return cp.max(cp.abs(a - b))
    if name == "relative_euclidean":
        numerator = cp.sqrt(cp.sum((a - b) ** 2))
        denominator = cp.sqrt(cp.sum(a**2))
        return numerator / denominator
    raise ValueError(f"unknown metric: {name}")


def cupy_metrics(a, b, cp) -> dict[str, object]:
    """Return all metrics with CuPy; values remain on the GPU."""
    return {name: cupy_metric(name, a, b, cp) for name in METRICS}


def cupy_metric_explicit(name: str, a, b, cp):
    """Compute a metric after naming intermediate arrays explicitly."""
    _check_pair(a, b)
    difference = a - b
    if name == "mean_abs":
        absolute_difference = cp.abs(difference)
        return cp.mean(absolute_difference)
    if name == "max_abs":
        absolute_difference = cp.abs(difference)
        return cp.max(absolute_difference)
    if name == "relative_euclidean":
        squared_difference = difference * difference
        squared_a = a * a
        return cp.sqrt(cp.sum(squared_difference)) / cp.sqrt(cp.sum(squared_a))
    raise ValueError(f"unknown metric: {name}")
