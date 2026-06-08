#!/usr/bin/env python3
"""Build features.csv from essays_base + annotations + n-gram LM."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

import pandas as pd
import typer

from ielts_essay_scoring.embeddings.word2vec_trainer import load_keyed_vectors
from ielts_essay_scoring.features.build_features import extract_all_features
from ielts_essay_scoring.lm.ngram_lm import NgramLanguageModel

app = typer.Typer(add_completion=False)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("build_features")


@app.command()
def main(
    essays_path: Path = typer.Option(
        Path("data/processed/essays_base.csv"), "--essays", exists=True
    ),
    annotations_path: Path = typer.Option(
        Path("data/annotations/essays_annotated.jsonl"), "--annotations"
    ),
    lm_path: Path = typer.Option(Path("data/processed/ngram_lm.pkl"), "--lm-path"),
    output_path: Path = typer.Option(
        Path("data/processed/features.csv"), "--output", "-o"
    ),
    awl_path: Path = typer.Option(
        Path("tests/fixtures/academic_word_list.txt"), "--awl-path"
    ),
    kv_path: Path = typer.Option(
        Path("data/processed/word2vec_ielts.kv"), "--kv-path"
    ),
    limit: int = typer.Option(0, "--limit"),
) -> None:
    df = pd.read_csv(essays_path)
    if limit > 0:
        df = df.head(limit)

    annotations: dict[str, dict] = {}
    if annotations_path.exists():
        with annotations_path.open(encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                annotations[rec["id"]] = rec
        log.info("Loaded %d annotation records", len(annotations))
    else:
        log.warning("No annotations at %s — GRA/NLP features will be zero", annotations_path)

    lm: NgramLanguageModel | None = None
    if lm_path.exists():
        lm = NgramLanguageModel.load(lm_path)
        log.info("Loaded LM from %s (vocab=%d)", lm_path, len(lm.vocab))
    else:
        log.warning("LM not found at %s — perplexity features will be 0", lm_path)

    kv = None
    if kv_path.exists():
        kv = load_keyed_vectors(kv_path)
        log.info("Loaded Word2Vec from %s (vocab=%d)", kv_path, len(kv))
    else:
        log.warning("Word2Vec not found at %s — embedding features use fallback", kv_path)

    corpus_words: Counter[str] = Counter()
    if lm_path.exists() and lm is not None:
        for w in lm.vocab:
            if w not in {"<unk>", "<s>", "</s>"}:
                corpus_words[w] = 1

    rows: list[dict] = []
    for i, row in df.iterrows():
        eid = str(row["id"])
        ann = annotations.get(eid)
        feats = extract_all_features(
            prompt=str(row["prompt"]),
            essay=str(row["essay"]),
            annotation=ann,
            lm=lm,
            awl_path=awl_path if awl_path.exists() else None,
            corpus_word_freq=corpus_words if corpus_words else None,
            kv=kv,
        )
        record = {
            "id": eid,
            "band": row["band"],
            "split": row.get("split", ""),
            "source": row.get("source", ""),
            **feats,
        }
        rows.append(record)
        if (i + 1) % 1000 == 0:
            log.info("Processed %d / %d", i + 1, len(df))

    out_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    log.info("Wrote %s with %d rows, %d feature columns", output_path, len(out_df), len(out_df.columns) - 4)


if __name__ == "__main__":
    app()
