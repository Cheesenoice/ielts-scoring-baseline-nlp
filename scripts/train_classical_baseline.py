#!/usr/bin/env python3
"""Train classical ML baselines (Module 6) with 5-fold CV."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import pandas as pd
import typer

from ielts_essay_scoring.models.classical_training import (
    ModelName,
    evaluate_predictions,
    feature_columns,
    fit_full_model,
    load_config,
    load_training_frame,
    prepare_xy,
    run_cv,
    save_metrics,
    save_model,
    xgboost_feature_importance,
)

app = typer.Typer(add_completion=False)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train_classical_baseline")


def _maybe_log_wandb(model_name: str, metrics: dict, config: dict) -> None:
    if os.environ.get("WANDB_DISABLED", "").lower() in {"1", "true", "yes"}:
        return
    try:
        import wandb
    except ImportError:
        return
    project = config.get("tracking", {}).get("wandb_project", "ielts-essay-scoring")
    run_name = f"module06_baseline_{model_name}"
    wandb.init(project=project, name=run_name, config={"model": model_name}, reinit=True)
    wandb.log({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
    wandb.finish()


@app.command()
def main(
    model: ModelName = typer.Option("ridge", "--model", "-m"),
    essays_path: Path = typer.Option(Path("data/processed/essays_base.csv")),
    features_path: Path = typer.Option(Path("data/processed/features.csv")),
    config_path: Path = typer.Option(Path("configs/default.yaml")),
    output_dir: Path = typer.Option(Path("outputs/module06")),
    cv_folds: int = typer.Option(5, "--cv"),
    limit: int = typer.Option(0, "--limit"),
    skip_cv: bool = typer.Option(False, "--skip-cv"),
) -> None:
    config = load_config(config_path)
    seed = int(config["project"]["random_seed"])
    df = load_training_frame(essays_path, features_path)
    if limit > 0:
        df = df.head(limit)

    cv_df = df[df["split"].isin(["train", "val"])].copy()
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    log.info("Dataset: total=%d train=%d val=%d test=%d", len(df), len(train_df), len(val_df), len(test_df))

    cv_metrics: dict = {}
    fold_metrics: list = []
    if not skip_cv:
        log.info("Running %d-fold CV on train+val (%d rows)", cv_folds, len(cv_df))
        cv_metrics, fold_metrics = run_cv(cv_df, model, config, n_splits=cv_folds, random_state=seed)
        log.info("CV QWK=%.3f MAE=%.3f", cv_metrics["quadratic_weighted_kappa"], cv_metrics["mae"])

    log.info("Training final model on train split (%d rows)", len(train_df))
    pipeline, feat_cols = fit_full_model(train_df, model, config, val_df=val_df)

    x_test, y_test, _ = prepare_xy(test_df, model)
    if model == "xgb":
        from ielts_essay_scoring.models.classical_training import _predict_xgb_pipeline

        y_pred = _predict_xgb_pipeline(pipeline, x_test)
    else:
        y_pred = pipeline.predict(x_test)

    test_metrics = evaluate_predictions(y_test, y_pred)
    log.info(
        "Test QWK=%.3f MAE=%.3f exact=%.3f",
        test_metrics["quadratic_weighted_kappa"],
        test_metrics["mae"],
        test_metrics["accuracy_exact"],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_name": model,
        "feature_columns": feat_cols,
        "cv_folds": cv_folds,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
    }
    save_model(output_dir / f"{model}_model.joblib", pipeline, metadata)
    save_metrics(
        output_dir / f"{model}_metrics.json",
        {
            "model": model,
            "cv": cv_metrics,
            "cv_folds_detail": fold_metrics,
            "test": test_metrics,
        },
    )

    preds_path = output_dir / f"{model}_test_predictions.csv"
    pred_df = test_df[["id", "band", "split", "source"]].copy()
    pred_df["y_pred"] = y_pred
    pred_df["model_name"] = model
    pred_df.to_csv(preds_path, index=False)

    if model == "xgb" and feat_cols:
        fi = xgboost_feature_importance(pipeline, feat_cols)
        fi.to_csv(output_dir / f"{model}_feature_importance.csv", index=False)

    _maybe_log_wandb(model, {**{f"cv_{k}": v for k, v in cv_metrics.items()}, **{f"test_{k}": v for k, v in test_metrics.items()}}, config)
    log.info("Saved artifacts to %s", output_dir)


if __name__ == "__main__":
    app()
