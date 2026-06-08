from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ielts_essay_scoring.models.ordinal_logreg import OrdinalLogisticAT


def build_tfidf_ridge_pipeline(
    text_column: str = "essay",
    numeric_columns: list[str] | None = None,
    max_features: int = 20000,
    alpha: float = 1.0,
) -> Pipeline:
    """Build TF-IDF text (+ optional numeric features) + Ridge regression."""
    numeric_columns = numeric_columns or []

    if not numeric_columns:
        return Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(max_features=max_features, ngram_range=(1, 2)),
                ),
                ("model", Ridge(alpha=alpha)),
            ]
        )

    transformers: list[tuple] = [
        (
            "tfidf",
            TfidfVectorizer(max_features=max_features, ngram_range=(1, 2)),
            text_column,
        ),
        ("numeric", StandardScaler(), numeric_columns),
    ]
    features = ColumnTransformer(transformers=transformers)
    return Pipeline(
        steps=[
            ("features", features),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def build_tfidf_ordinal_pipeline(
    text_column: str = "essay",
    max_features: int = 20000,
    alpha: float = 1.0,
) -> Pipeline:
    """TF-IDF + proportional-odds ordinal logistic regression (mord LogisticAT)."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(max_features=max_features, ngram_range=(1, 2)),
            ),
            ("model", OrdinalLogisticAT(alpha=alpha)),
        ]
    )
