from __future__ import annotations

from typing import Union

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.metrics import cohen_kappa_score

from ielts_essay_scoring.data.label_normalization import round_to_half


def rounded_half_array(values: Union[list[float], np.ndarray]) -> np.ndarray:
    return np.array([round_to_half(float(value)) for value in values])


def half_band_class_array(values: Union[list[float], np.ndarray]) -> np.ndarray:
    return np.array([int(round_to_half(float(value)) * 2) for value in values])


def scoring_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    true = rounded_half_array(y_true)
    pred = rounded_half_array(y_pred)
    true_classes = half_band_class_array(true)
    pred_classes = half_band_class_array(pred)
    return {
        "mae": float(mean_absolute_error(true, pred)),
        "rmse": float(mean_squared_error(true, pred) ** 0.5),
        "accuracy_exact": float(accuracy_score(true_classes, pred_classes)),
        "accuracy_within_half": float(np.mean(np.abs(true - pred) <= 0.5)),
        "accuracy_within_one": float(np.mean(np.abs(true - pred) <= 1.0)),
        "weighted_f1": float(
            f1_score(true_classes, pred_classes, average="weighted", zero_division=0)
        ),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(true_classes, pred_classes, weights="quadratic")
        ),
    }
