#!/usr/bin/env python3
"""Evaluate a saved classical baseline on a data split."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer

from ielts_essay_scoring.models.classical_training import (
    evaluate_predictions,
    load_model,
    load_training_frame,
    prepare_xy,
)

app = typer.Typer(add_completion=False)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("evaluate_classical_baseline")


@app.command()
def main(
    model_path: Path = typer.Option(Path("outputs/module06/ridge_model.joblib")),
    essays_path: Path = typer.Option(Path("data/processed/essays_base.csv")),
    features_path: Path = typer.Option(Path("data/processed/features.csv")),
    split: str = typer.Option("test", "--split"),
    output_path: Path = typer.Option(Path("outputs/module06/ridge_eval.json")),
) -> None:
    pipeline, metadata = load_model(model_path)
    model_name = metadata.get("model_name", model_path.stem.replace("_model", ""))
    df = load_training_frame(essays_path, features_path)
    df = df[df["split"] == split].copy()
    if df.empty:
        raise typer.BadParameter(f"No rows for split={split!r}")

    x, y, _ = prepare_xy(df, model_name)
    if model_name == "xgb":
        from ielts_essay_scoring.models.classical_training import _predict_xgb_pipeline

        y_pred = _predict_xgb_pipeline(pipeline, x)
    else:
        y_pred = pipeline.predict(x)

    metrics = evaluate_predictions(y, y_pred)
    payload = {"model": model_name, "split": split, "n_rows": len(df), "metrics": metrics}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("Split=%s n=%d QWK=%.3f MAE=%.3f", split, len(df), metrics["quadratic_weighted_kappa"], metrics["mae"])
    log.info("Wrote %s", output_path)


if __name__ == "__main__":
    app()
