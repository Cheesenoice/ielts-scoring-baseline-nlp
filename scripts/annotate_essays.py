"""Phase 2 orchestrator: read essays_base.csv, run NLP annotation, write JSONL.

Usage::

    python scripts/annotate_essays.py \\
        --input data/processed/essays_base.csv \\
        --output data/annotations/essays_annotated.jsonl \\
        --batch-size 32 \\
        --limit 0          # 0 = all rows; positive = first N rows for smoke tests

Output: one JSON record per line with the schema documented in
``SpacyAnnotator.annotate_essay``.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import typer

from ielts_essay_scoring.nlp.annotator import SpacyAnnotator

app = typer.Typer(add_completion=False)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("annotate_essays")


@app.command()
def main(
    input_path: Path = typer.Option(
        Path("data/processed/essays_base.csv"), "--input", "-i", exists=True
    ),
    output_path: Path = typer.Option(
        Path("data/annotations/essays_annotated.jsonl"), "--output", "-o"
    ),
    batch_size: int = typer.Option(32, "--batch-size"),
    limit: int = typer.Option(0, "--limit", help="0 = all rows, positive = first N"),
    include_tokens: bool = typer.Option(
        False,
        "--include-tokens",
        help="If true, include per-token annotation. Default off (large output).",
    ),
    disable_grammar: bool = typer.Option(
        False,
        "--no-grammar",
        help="Skip LanguageTool grammar check (faster).",
    ),
    model: str = typer.Option("en_core_web_sm", "--model"),
    progress_every: int = typer.Option(200, "--progress-every"),
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Loading %s ...", input_path)
    df = pd.read_csv(input_path)
    if limit > 0:
        df = df.head(limit).reset_index(drop=True)
    log.info("Annotating %d essays (batch=%d, include_tokens=%s, grammar=%s)",
             len(df), batch_size, include_tokens, not disable_grammar)

    annotator = SpacyAnnotator(model_name=model, enable_grammar=not disable_grammar)
    if not disable_grammar and annotator.grammar_checker is not None:
        log.info(
            "LanguageTool available: %s",
            annotator.grammar_checker.is_available(),
        )

    essays_iter = ((str(row["id"]), str(row["essay"])) for _, row in df.iterrows())

    t0 = time.time()
    written = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for record in annotator.annotate_essays(
            essays_iter, batch_size=batch_size, include_tokens=include_tokens
        ):
            fh.write(json.dumps(record, ensure_ascii=False))
            fh.write("\n")
            written += 1
            if written % progress_every == 0:
                elapsed = time.time() - t0
                rate = written / max(elapsed, 1e-9)
                log.info(
                    "%5d / %5d done (%.1f essays/sec, elapsed %.1fs)",
                    written,
                    len(df),
                    rate,
                    elapsed,
                )

    elapsed = time.time() - t0
    rate = written / max(elapsed, 1e-9)
    log.info(
        "Wrote %d records to %s in %.1fs (%.1f essays/sec)",
        written,
        output_path,
        elapsed,
        rate,
    )


if __name__ == "__main__":
    app()
