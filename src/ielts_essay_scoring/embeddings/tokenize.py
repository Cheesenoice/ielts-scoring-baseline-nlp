"""Tokenization helpers for embedding training (lowercase at train time only)."""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"\b\w+\b")


def tokenize_for_embedding(text: str) -> list[str]:
    """Lowercase word tokens for embedding lookup/training."""
    return _WORD_RE.findall(text.lower())


def sentences_from_text(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p.strip()]
