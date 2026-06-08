#!/usr/bin/env python3
"""Train Word2Vec skip-gram on IELTS train split."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import typer
import yaml

from ielts_essay_scoring.embeddings.word2vec_trainer import save_keyed_vectors, train_word2vec

app = typer.Typer(add_completion=False)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train_word2vec")


@app.command()
def main(
    essays_path: Path = typer.Option(Path("data/processed/essays_base.csv")),
    config_path: Path = typer.Option(Path("configs/default.yaml")),
    output_path: Path = typer.Option(Path("data/processed/word2vec_ielts.kv")),
    split: str = typer.Option("train", "--split"),
    epochs: int = typer.Option(5, "--epochs"),
    limit: int = typer.Option(0, "--limit"),
) -> None:
    with config_path.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    emb = cfg["embeddings"]
    seed = int(cfg["project"]["random_seed"])

    df = pd.read_csv(essays_path)
    df = df[df["split"] == split]
    if limit > 0:
        df = df.head(limit)
    texts = df["essay"].astype(str).tolist()
    log.info("Training Word2Vec on %d essays (split=%s)", len(texts), split)

    model = train_word2vec(
        texts,
        vector_size=int(emb["vector_size"]),
        window=int(emb["window"]),
        min_count=int(emb["min_count"]),
        negative=int(emb["negative"]),
        epochs=epochs,
        seed=seed,
    )
    save_keyed_vectors(model, output_path)
    log.info(
        "Saved %s — vocab=%d vector_size=%d",
        output_path,
        len(model.wv),
        model.vector_size,
    )


if __name__ == "__main__":
    app()
