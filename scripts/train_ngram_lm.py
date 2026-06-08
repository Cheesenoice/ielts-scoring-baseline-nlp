#!/usr/bin/env python3
"""Train n-gram LM on reference corpus (train-split essays by default)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import typer

from ielts_essay_scoring.lm.ngram_lm import NgramLanguageModel

app = typer.Typer(add_completion=False)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train_ngram_lm")


@app.command()
def main(
    essays_path: Path = typer.Option(
        Path("data/processed/essays_base.csv"), "--essays", exists=True
    ),
    output_corpus: Path = typer.Option(
        Path("data/raw/reference_corpus.txt"), "--corpus-output"
    ),
    model_path: Path = typer.Option(
        Path("data/processed/ngram_lm.pkl"), "--model-output"
    ),
    split: str = typer.Option("train", "--split", help="Use only this split for LM training"),
    order: int = typer.Option(3, "--order"),
    discount: float = typer.Option(0.75, "--discount"),
) -> None:
    df = pd.read_csv(essays_path)
    if split:
        df = df[df["split"] == split]
    log.info("Building reference corpus from %d essays (split=%s)", len(df), split)

    lines = df["essay"].astype(str).tolist()
    output_corpus.parent.mkdir(parents=True, exist_ok=True)
    output_corpus.write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote %s", output_corpus)

    lm = NgramLanguageModel(order=order, discount=discount)
    lm.fit(lines)
    lm.save(model_path)
    log.info(
        "Saved %s (order=%d, vocab=%d, tokens=%d)",
        model_path,
        lm.order,
        len(lm.vocab),
        lm.total_tokens,
    )


if __name__ == "__main__":
    app()
