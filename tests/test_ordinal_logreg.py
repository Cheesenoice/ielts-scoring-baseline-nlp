"""Tests for ordinal logistic regression wrapper."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from ielts_essay_scoring.models.classical_baseline import build_tfidf_ordinal_pipeline
from ielts_essay_scoring.models.ordinal_logreg import OrdinalLogisticAT


def test_ordinal_logistic_at_predicts_half_bands() -> None:
    texts = [
        "education is very important for society",
        "technology has changed modern communication",
        "students should learn practical skills",
        "government must invest in public education",
    ] * 5
    y = np.array([5.0, 5.5, 6.0, 6.5, 7.0] * 4, dtype=float)
    model = OrdinalLogisticAT(alpha=1.0)
    vec = TfidfVectorizer(max_features=50)
    x = vec.fit_transform(texts)
    model.fit(x, y)
    pred = model.predict(x)
    assert pred.shape == y.shape
    assert all(v * 2 == round(v * 2) for v in pred)


def test_tfidf_ordinal_pipeline_smoke() -> None:
    df_text = ["essay about education"] * 8 + ["essay about technology"] * 8
    y = [5.0] * 4 + [6.0] * 4 + [7.0] * 4 + [8.0] * 4
    pipe = build_tfidf_ordinal_pipeline(max_features=20)
    pipe.fit(df_text, y)
    pred = pipe.predict(df_text[:2])
    assert len(pred) == 2
