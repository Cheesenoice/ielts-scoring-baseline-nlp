"""Ordinal logistic regression (proportional-odds) for IELTS band prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
from mord import LogisticAT
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import LabelEncoder

from ielts_essay_scoring.data.label_normalization import decode_half_band, encode_half_band, round_to_half


class OrdinalLogisticAT(BaseEstimator, RegressorMixin):
    """Sklearn-compatible wrapper around mord.LogisticAT for half-band scores."""

    def __init__(self, alpha: float = 1.0, max_iter: int = 200) -> None:
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, X: Any, y: Any) -> OrdinalLogisticAT:
        bands = np.array([round_to_half(float(v)) for v in y], dtype=float)
        encoded = np.array([encode_half_band(v) for v in bands], dtype=int)
        self.label_encoder_ = LabelEncoder()
        y_ord = self.label_encoder_.fit_transform(encoded)
        self.model_ = LogisticAT(alpha=self.alpha, max_iter=self.max_iter, verbose=0)
        self.model_.fit(X, y_ord)
        return self

    def predict(self, X: Any) -> np.ndarray:
        pred_ord = self.model_.predict(X)
        pred_encoded = self.label_encoder_.classes_[pred_ord.astype(int)]
        return np.array([decode_half_band(int(v)) for v in pred_encoded], dtype=float)
