"""Shared helpers for classical baseline training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ielts_essay_scoring.data.label_normalization import encode_half_band, round_to_half
from ielts_essay_scoring.evaluation.metrics import scoring_metrics
from ielts_essay_scoring.models.classical_baseline import (
    build_tfidf_ordinal_pipeline,
    build_tfidf_ridge_pipeline,
)
from ielts_essay_scoring.models.xgboost_pipeline import build_xgboost_pipeline

ModelName = Literal["ridge", "ordinal", "xgb"]

META_COLUMNS = {"id", "band", "split", "source"}
TEXT_COLUMNS = {"prompt", "essay", "raw_evaluation"}
EMBEDDING_STUB_COLUMNS: set[str] = set()


def load_config(path: Path = Path("configs/default.yaml")) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_training_frame(
    essays_path: Path = Path("data/processed/essays_base.csv"),
    features_path: Path = Path("data/processed/features.csv"),
) -> pd.DataFrame:
    essays = pd.read_csv(essays_path)
    features = pd.read_csv(features_path)
    merged = essays.merge(features, on="id", how="inner", suffixes=("", "_feat"))
    drop_cols = [c for c in merged.columns if c.endswith("_feat")]
    merged = merged.drop(columns=drop_cols)
    return merged


def feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = META_COLUMNS | TEXT_COLUMNS | EMBEDDING_STUB_COLUMNS
    cols = [c for c in df.columns if c not in exclude]
    return [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]


def build_model_pipeline(model_name: ModelName, config: dict[str, Any]) -> Pipeline:
    tfidf_max = int(config["features"]["tfidf_max_features"])
    if model_name == "ordinal":
        tfidf_max = int(config["models"]["ordinal"].get("tfidf_max_features", tfidf_max))
    xgb_cfg = config["models"]["xgboost"]
    if model_name == "ridge":
        return build_tfidf_ridge_pipeline(max_features=tfidf_max)
    if model_name == "ordinal":
        return build_tfidf_ordinal_pipeline(max_features=tfidf_max)
    if model_name == "xgb":
        return build_xgboost_pipeline(
            max_depth=int(xgb_cfg["max_depth"]),
            learning_rate=float(xgb_cfg["learning_rate"]),
            n_estimators=int(xgb_cfg["n_estimators"]),
            reg_lambda=float(xgb_cfg["reg_lambda"]),
            early_stopping_rounds=int(xgb_cfg["early_stopping_rounds"]),
            random_state=int(config["project"]["random_seed"]),
        )
    raise ValueError(f"Unknown model: {model_name}")


def prepare_xy(
    df: pd.DataFrame, model_name: ModelName
) -> tuple[Any, np.ndarray, list[str] | None]:
    y = np.array([round_to_half(float(v)) for v in df["band"]], dtype=float)
    if model_name in {"ridge", "ordinal"}:
        return df["essay"].astype(str).tolist(), y, None
    feat_cols = feature_columns(df)
    return df[feat_cols].to_numpy(dtype=float), y, feat_cols


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return scoring_metrics(y_true.tolist(), y_pred.tolist())


def _fit_xgb_pipeline(
    pipeline: Pipeline,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    use_early_stopping: bool = True,
) -> Pipeline:
    scaler = pipeline.named_steps["scaler"]
    model = pipeline.named_steps["model"]
    x_train_scaled = scaler.fit_transform(x_train)
    if use_early_stopping and x_val is not None and y_val is not None:
        model.fit(
            x_train_scaled,
            y_train,
            eval_set=[(scaler.transform(x_val), y_val)],
        )
    else:
        saved_es = model.early_stopping_rounds
        model.early_stopping_rounds = None
        model.fit(x_train_scaled, y_train)
        model.early_stopping_rounds = saved_es
    return pipeline


def _predict_xgb_pipeline(pipeline: Pipeline, x: np.ndarray) -> np.ndarray:
    scaler = pipeline.named_steps["scaler"]
    model = pipeline.named_steps["model"]
    return model.predict(scaler.transform(x))


def run_cv(
    df: pd.DataFrame,
    model_name: ModelName,
    config: dict[str, Any],
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Run stratified K-fold CV; return mean metrics and per-fold metrics."""
    strat_labels = [encode_half_band(v) for v in df["band"]]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_metrics: list[dict[str, float]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(df, strat_labels), start=1):
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]
        pipeline = build_model_pipeline(model_name, config)
        x_train, y_train, feat_cols = prepare_xy(train_df, model_name)
        x_val, y_val, _ = prepare_xy(val_df, model_name)

        if model_name == "xgb":
            pipeline = build_model_pipeline(model_name, config)
            pipeline.named_steps["model"].early_stopping_rounds = None
            _fit_xgb_pipeline(
                pipeline,
                np.asarray(x_train, dtype=float),
                y_train,
                use_early_stopping=False,
            )
            y_pred = _predict_xgb_pipeline(pipeline, np.asarray(x_val, dtype=float))
        else:
            pipeline.fit(x_train, y_train)
            y_pred = pipeline.predict(x_val)

        metrics = evaluate_predictions(y_val, y_pred)
        metrics["fold"] = float(fold_idx)
        fold_metrics.append(metrics)

    metric_keys = [
        "mae",
        "rmse",
        "accuracy_exact",
        "accuracy_within_half",
        "accuracy_within_one",
        "weighted_f1",
        "quadratic_weighted_kappa",
    ]
    mean_metrics = {
        key: float(np.mean([m[key] for m in fold_metrics])) for key in metric_keys
    }
    std_metrics = {
        f"{key}_std": float(np.std([m[key] for m in fold_metrics])) for key in metric_keys
    }
    return {**mean_metrics, **std_metrics}, fold_metrics


def fit_full_model(
    df: pd.DataFrame,
    model_name: ModelName,
    config: dict[str, Any],
    val_df: pd.DataFrame | None = None,
) -> tuple[Pipeline, list[str] | None]:
    pipeline = build_model_pipeline(model_name, config)
    x_train, y_train, feat_cols = prepare_xy(df, model_name)

    if model_name == "xgb" and val_df is not None and len(val_df) > 0:
        x_val, y_val, _ = prepare_xy(val_df, model_name)
        _fit_xgb_pipeline(
            pipeline,
            np.asarray(x_train, dtype=float),
            y_train,
            np.asarray(x_val, dtype=float),
            y_val,
            use_early_stopping=True,
        )
    elif model_name == "xgb":
        _fit_xgb_pipeline(
            pipeline,
            np.asarray(x_train, dtype=float),
            y_train,
            use_early_stopping=False,
        )
    else:
        pipeline.fit(x_train, y_train)

    return pipeline, feat_cols


def save_model(path: Path, pipeline: Pipeline, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, path)
def save_metrics(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_model(path: Path) -> tuple[Pipeline, dict[str, Any]]:
    obj = joblib.load(path)
    return obj["pipeline"], obj.get("metadata", {})


def xgboost_feature_importance(
    pipeline: Pipeline, feature_names: list[str]
) -> pd.DataFrame:
    importances = pipeline.named_steps["model"].feature_importances_()
    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
