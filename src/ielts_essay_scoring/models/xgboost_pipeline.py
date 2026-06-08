"""XGBoost regressor on engineered NLP features."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from ielts_essay_scoring.data.label_normalization import round_to_half


class HalfBandXGBRegressor(BaseEstimator, RegressorMixin):
    """XGBoost regression with half-band rounding on predictions."""

    def __init__(
        self,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        n_estimators: int = 500,
        reg_lambda: float = 1.0,
        early_stopping_rounds: int | None = 20,
        random_state: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.reg_lambda = reg_lambda
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

    def fit(
        self,
        X: Any,
        y: Any,
        eval_set: list[tuple[Any, Any]] | None = None,
    ) -> HalfBandXGBRegressor:
        fit_params: dict[str, Any] = {}
        if eval_set is not None and self.early_stopping_rounds:
            fit_params["eval_set"] = eval_set
            fit_params["verbose"] = False
        self.model_ = XGBRegressor(
            objective="reg:squarederror",
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            n_estimators=self.n_estimators,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            n_jobs=-1,
            early_stopping_rounds=self.early_stopping_rounds,
        )
        self.model_.fit(X, np.asarray(y, dtype=float), **fit_params)
        return self

    def predict(self, X: Any) -> np.ndarray:
        raw = self.model_.predict(X)
        return np.array([round_to_half(float(v)) for v in raw], dtype=float)

    def feature_importances_(self) -> np.ndarray:
        return self.model_.feature_importances_


def build_xgboost_pipeline(
    max_depth: int = 6,
    learning_rate: float = 0.05,
    n_estimators: int = 500,
    reg_lambda: float = 1.0,
    early_stopping_rounds: int | None = 20,
    random_state: int = 42,
) -> Pipeline:
    """StandardScaler + XGBoost regressor for numeric feature matrices."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                HalfBandXGBRegressor(
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    n_estimators=n_estimators,
                    reg_lambda=reg_lambda,
                    early_stopping_rounds=early_stopping_rounds,
                    random_state=random_state,
                ),
            ),
        ]
    )
