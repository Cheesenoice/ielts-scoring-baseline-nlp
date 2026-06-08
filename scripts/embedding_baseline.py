#!/usr/bin/env python3
"""Embedding-averaged + Ridge baseline (Module 7)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import typer
import yaml
from gensim.models import KeyedVectors
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ielts_essay_scoring.embeddings.pooling import mean_pool, oov_rate
from ielts_essay_scoring.embeddings.word2vec_trainer import load_keyed_vectors
from ielts_essay_scoring.evaluation.metrics import scoring_metrics

app = typer.Typer(add_completion=False)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("embedding_baseline")


def _pool_matrix(texts: list[str], kv: KeyedVectors) -> np.ndarray:
    dim = kv.vector_size
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        out[i] = mean_pool(text, kv)
    return out


def _maybe_wandb(name: str, metrics: dict, cfg: dict) -> None:
    if os.environ.get("WANDB_DISABLED", "").lower() in {"1", "true", "yes"}:
        return
    try:
        import wandb
    except ImportError:
        return
    project = cfg.get("tracking", {}).get("wandb_project", "ielts-essay-scoring")
    wandb.init(project=project, name=name, reinit=True)
    wandb.log(metrics)
    wandb.finish()


@app.command()
def main(
    essays_path: Path = typer.Option(Path("data/processed/essays_base.csv")),
    config_path: Path = typer.Option(Path("configs/default.yaml")),
    kv_path: Path = typer.Option(Path("data/processed/word2vec_ielts.kv")),
    output_dir: Path = typer.Option(Path("outputs/module07")),
    alpha: float = typer.Option(1.0, "--alpha"),
) -> None:
    with config_path.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if not kv_path.exists():
        raise typer.BadParameter(f"KeyedVectors not found: {kv_path}. Run train_word2vec.py first.")

    kv = load_keyed_vectors(kv_path)
    log.info("Loaded kv vocab=%d", len(kv))
    df = pd.read_csv(essays_path)
    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]

    log.info("Pooling train essays (%d)...", len(train_df))
    x_train = _pool_matrix(train_df["essay"].astype(str).tolist(), kv)
    y_train = train_df["band"].astype(float).tolist()
    log.info("Pooling test essays (%d)...", len(test_df))
    x_test = _pool_matrix(test_df["essay"].astype(str).tolist(), kv)
    y_test = test_df["band"].astype(float).tolist()

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )
    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)

    metrics = scoring_metrics(y_test, y_pred.tolist())
    oov = oov_rate(test_df["essay"].astype(str).tolist(), kv)
    log.info(
        "Test QWK=%.3f MAE=%.3f OOV=%.1f%%",
        metrics["quadratic_weighted_kappa"],
        metrics["mae"],
        100 * oov,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": "embedding_mean_ridge",
        "kv_path": str(kv_path),
        "vocab_size": len(kv),
        "vector_size": kv.vector_size,
        "test_oov_rate": oov,
        "test": metrics,
    }
    (output_dir / "embedding_baseline_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    pred_df = test_df[["id", "band", "split", "source"]].copy()
    pred_df["y_pred"] = y_pred
    pred_df["model_name"] = "embedding_mean_ridge"
    pred_df.to_csv(output_dir / "embedding_test_predictions.csv", index=False)

    import joblib

    joblib.dump(pipeline, output_dir / "embedding_ridge_model.joblib")

    _maybe_wandb("module07_embedding_ridge", {f"test_{k}": v for k, v in metrics.items()}, cfg)
    log.info("Saved artifacts to %s", output_dir)


if __name__ == "__main__":
    app()
