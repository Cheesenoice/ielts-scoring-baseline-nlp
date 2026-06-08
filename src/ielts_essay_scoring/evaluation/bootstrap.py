"""Bootstrap confidence intervals for scoring metrics."""

from __future__ import annotations

from typing import Callable

import numpy as np


def bootstrap_ci(
    y_true: list[float] | np.ndarray,
    y_pred: list[float] | np.ndarray,
    metric_fn: Callable[[list[float], list[float]], float],
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Percentile bootstrap CI.

    Returns (point_estimate, lower, upper).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    if n == 0:
        return float("nan"), float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    point = metric_fn(y_true.tolist(), y_pred.tolist())
    stats = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        stats[i] = metric_fn(y_true[idx].tolist(), y_pred[idx].tolist())

    alpha = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(stats, [alpha, 1.0 - alpha])
    return float(point), float(lower), float(upper)
