"""Orchestrator: raw datasets -> cleaned + normalized + split essays_base.csv.

Usage:
    python scripts/ingest_datasets.py \
        --hf-path data/raw/chillies_hf.parquet \
        --kaggle-path data/raw/kaggle_raw_ielts.csv \
        --output data/processed/essays_base.csv

Any of the input paths may be omitted; at least one must exist.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer

from ielts_essay_scoring.data.cleaning import (
    clean_dataframe,
    deduplicate_essays,
    filter_min_words,
)
from ielts_essay_scoring.data.label_normalization import normalize_band
from ielts_essay_scoring.data.loaders import load_all
from ielts_essay_scoring.data.splits import (
    SplitRatios,
    assert_no_prompt_leakage,
    split_by_prompt,
    split_size_summary,
)

app = typer.Typer(add_completion=False)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ingest_datasets")


@app.command()
def main(
    output: Path = typer.Option(Path("data/processed/essays_base.csv"), "--output", "-o"),
    hf_path: Optional[Path] = typer.Option(None, "--hf-path"),
    kaggle_path: Optional[Path] = typer.Option(None, "--kaggle-path"),
    human_path: Optional[Path] = typer.Option(None, "--human-path"),
    min_words: int = typer.Option(20, "--min-words"),
    seed: int = typer.Option(42, "--seed"),
    train_ratio: float = typer.Option(0.8),
    val_ratio: float = typer.Option(0.1),
    test_ratio: float = typer.Option(0.1),
) -> None:
    log.info("Loading raw datasets...")
    df = load_all(hf_path=hf_path, kaggle_path=kaggle_path, human_path=human_path)
    log.info("Loaded %d raw rows from sources: %s", len(df), df["source"].unique().tolist())

    log.info("Light cleaning...")
    df = clean_dataframe(df)

    log.info("Normalizing bands...")
    valid_mask = df["band"].apply(lambda raw: _safe_normalize(raw) is not None)
    n_bad = (~valid_mask).sum()
    if n_bad:
        log.warning("Dropping %d rows with unparseable band", n_bad)
    df = df.loc[valid_mask].reset_index(drop=True)
    df["band"] = df["band"].apply(normalize_band)

    log.info("Filtering essays with < %d words...", min_words)
    before = len(df)
    df = filter_min_words(df, min_words=min_words)
    log.info("Dropped %d short essays (%d -> %d rows)", before - len(df), before, len(df))

    log.info("Deduplicating on (prompt, essay)...")
    before = len(df)
    df = deduplicate_essays(df)
    log.info("Dropped %d duplicates (%d -> %d rows)", before - len(df), before, len(df))

    log.info("Splitting by prompt with ratios train=%.2f val=%.2f test=%.2f", train_ratio, val_ratio, test_ratio)
    ratios = SplitRatios(train=train_ratio, val=val_ratio, test=test_ratio)
    df = split_by_prompt(df, ratios=ratios, seed=seed)
    assert_no_prompt_leakage(df)
    summary = split_size_summary(df)
    log.info("Split sizes: %s", summary)

    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    log.info("Wrote %s with %d rows and columns %s", output, len(df), df.columns.tolist())

    metadata = {
        "row_count": len(df),
        "split_sizes": summary,
        "source_counts": df["source"].value_counts().to_dict(),
        "band_distribution": df["band"].value_counts().sort_index().to_dict(),
        "seed": seed,
    }
    metadata_path = output.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2))
    log.info("Wrote %s", metadata_path)


def _safe_normalize(raw: object) -> Optional[float]:
    try:
        return normalize_band(raw)
    except (ValueError, TypeError):
        return None


if __name__ == "__main__":
    app()
