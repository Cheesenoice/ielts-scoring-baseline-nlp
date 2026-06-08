"""Light text cleaning utilities.

What we DO:
    - Strip whitespace, normalize newlines, dedupe rows, filter too-short essays.

What we DO NOT do (intentional):
    - Lowercase, remove punctuation, remove stopwords, correct grammar/spelling.
    Learner errors are LR/GRA scoring signals; preserving them is mandatory.
"""
from __future__ import annotations

import re

import pandas as pd

_WHITESPACE_RE = re.compile(r"[ \t]+")
_NEWLINE_RE = re.compile(r"\r\n?|\n")
_WORD_RE = re.compile(r"\b\w+\b")


def light_clean_text(text: str) -> str:
    """Clean transport noise without fixing learner language errors."""
    text = str(text)
    text = _NEWLINE_RE.sub("\n", text)
    text = _WHITESPACE_RE.sub(" ", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def is_valid_essay(text: str, min_words: int = 20) -> bool:
    words = _WORD_RE.findall(str(text))
    return len(words) >= min_words


def clean_dataframe(
    df: pd.DataFrame,
    essay_column: str = "essay",
    prompt_column: str = "prompt",
) -> pd.DataFrame:
    """Apply `light_clean_text` to essay and prompt columns in-place on a copy."""
    out = df.copy()
    out[essay_column] = out[essay_column].astype(str).map(light_clean_text)
    out[prompt_column] = out[prompt_column].astype(str).map(light_clean_text)
    return out


def filter_min_words(
    df: pd.DataFrame,
    min_words: int = 20,
    essay_column: str = "essay",
) -> pd.DataFrame:
    mask = df[essay_column].map(lambda t: is_valid_essay(t, min_words=min_words))
    return df.loc[mask].reset_index(drop=True)


def deduplicate_essays(
    df: pd.DataFrame,
    essay_column: str = "essay",
    prompt_column: str = "prompt",
) -> pd.DataFrame:
    """Remove exact duplicates on (prompt, essay) after cleaning.

    Fuzzy deduplication is intentionally NOT used here because near-duplicates may
    represent legitimate paraphrases by different test-takers.
    """
    return df.drop_duplicates(subset=[prompt_column, essay_column]).reset_index(drop=True)
