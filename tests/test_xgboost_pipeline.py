"""Tests for XGBoost feature pipeline."""

from __future__ import annotations

import numpy as np

from ielts_essay_scoring.models.xgboost_pipeline import HalfBandXGBRegressor, build_xgboost_pipeline


def test_half_band_xgb_regressor_rounds_predictions() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 6))
    y = np.array([5.0, 5.5, 6.0, 6.5, 7.0] * 8, dtype=float)
    model = HalfBandXGBRegressor(n_estimators=20, early_stopping_rounds=None, max_depth=3)
    model.fit(x, y)
    pred = model.predict(x)
    assert all(v * 2 == round(v * 2) for v in pred)


def test_xgboost_pipeline_smoke() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 5))
    y = np.linspace(5.0, 8.0, 30)
    pipe = build_xgboost_pipeline(n_estimators=15, early_stopping_rounds=None, max_depth=3)
    pipe.fit(x, y)
    pred = pipe.predict(x[:3])
    assert len(pred) == 3
