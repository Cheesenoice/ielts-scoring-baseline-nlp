"""Loaders that read raw essay datasets and emit DataFrames in the canonical schema.

Canonical schema columns:
    id, prompt, essay, band, source, raw_evaluation

`source` values:
    huggingface_ielts | kaggle_raw_ielts | human_collected

The loaders never touch text content beyond renaming columns and assigning ids. All
cleaning happens later in `ielts_essay_scoring.data.cleaning`.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import pandas as pd

CANONICAL_COLUMNS = ["id", "prompt", "essay", "band", "source", "raw_evaluation"]


def _stable_id(source: str, prompt: str, essay: str) -> str:
    """Stable 16-char id from (source, prompt, essay).

    Earlier versions hashed only ``prompt[:100]`` + ``essay[:200]`` which gave
    28 collisions on the chillies HF corpus (essays sharing identical opening
    paragraphs but differing later). Hashing the full content is fast (sha1 is
    ~1 GB/s) and uniqueness is preserved across all 8.8k essays.
    """
    payload = f"{source}|{prompt}|{essay}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:16]


def _ensure_canonical(df: pd.DataFrame, source: str) -> pd.DataFrame:
    if "raw_evaluation" not in df.columns:
        df["raw_evaluation"] = None
    df["source"] = source
    df["id"] = [
        _stable_id(source, str(p), str(e))
        for p, e in zip(df["prompt"].fillna(""), df["essay"].fillna(""))
    ]
    return df[CANONICAL_COLUMNS]


def load_huggingface_ielts(path: Path) -> pd.DataFrame:
    """Load the chillies/IELTS-writing-task-2-evaluation dataset from a local CSV/Parquet.

    Expected source columns: prompt, essay, evaluation, band.
    """
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)

    rename_map = {
        "prompt": "prompt",
        "essay": "essay",
        "band": "band",
        "evaluation": "raw_evaluation",
    }
    missing = [src for src in ("prompt", "essay", "band") if src not in df.columns]
    if missing:
        raise ValueError(f"HF dataset at {path} missing columns: {missing}")

    df = df.rename(columns=rename_map)
    if "raw_evaluation" not in df.columns:
        df["raw_evaluation"] = None
    return _ensure_canonical(df, source="huggingface_ielts")


def load_kaggle_raw_ielts(path: Path) -> pd.DataFrame:
    """Load the arsenycheplukov/raw-ielts-essays Kaggle dataset from a CSV.

    Expected source columns include at minimum: title, text, overall_score. Optional
    rubric columns (task_response, coherence_and_cohesion, etc.) are dropped here; they
    will be re-derived later via the teacher LLM in Phase 9.
    """
    path = Path(path)
    df = pd.read_csv(path)

    rename_map = {
        "title": "prompt",
        "text": "essay",
        "overall_score": "band",
    }
    missing = [src for src in ("title", "text", "overall_score") if src not in df.columns]
    if missing:
        raise ValueError(f"Kaggle dataset at {path} missing columns: {missing}")

    df = df.rename(columns=rename_map)
    df["raw_evaluation"] = None
    return _ensure_canonical(df, source="kaggle_raw_ielts")


def load_human_collected(path: Path) -> pd.DataFrame:
    """Load a hand-curated CSV in canonical schema (used for the human-review subset)."""
    df = pd.read_csv(Path(path))
    required = {"prompt", "essay", "band"}
    if not required.issubset(df.columns):
        raise ValueError(f"Human-collected CSV missing columns: {required - set(df.columns)}")
    if "raw_evaluation" not in df.columns:
        df["raw_evaluation"] = None
    return _ensure_canonical(df, source="human_collected")


def load_all(
    hf_path: Optional[Path] = None,
    kaggle_path: Optional[Path] = None,
    human_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Load any combination of available sources and concatenate them."""
    frames: list[pd.DataFrame] = []
    if hf_path is not None and Path(hf_path).exists():
        frames.append(load_huggingface_ielts(hf_path))
    if kaggle_path is not None and Path(kaggle_path).exists():
        frames.append(load_kaggle_raw_ielts(kaggle_path))
    if human_path is not None and Path(human_path).exists():
        frames.append(load_human_collected(human_path))
    if not frames:
        raise FileNotFoundError(
            "No raw dataset found at provided paths. Download HF or Kaggle data first."
        )
    return pd.concat(frames, ignore_index=True)
