"""Lexical Resource (LR) features — type-token, academic words, repetition."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

_WORD_RE = re.compile(r"\b\w+\b")

# Coxhead AWL subset (fixture also at tests/fixtures/academic_word_list.txt)
_DEFAULT_AWL = {
    "analysis", "approach", "area", "assessment", "assume", "authority", "available",
    "benefit", "concept", "consistent", "constitutional", "context", "contract",
    "create", "data", "definition", "derived", "distribution", "economic", "environment",
    "establish", "estimate", "evidence", "export", "factors", "financial", "formula",
    "function", "identify", "income", "indicate", "individual", "interpretation",
    "involved", "issues", "labour", "legal", "legislation", "major", "method", "occur",
    "percent", "period", "policy", "principle", "procedure", "process", "required",
    "research", "response", "role", "section", "sector", "significant", "similar",
    "source", "specific", "structure", "theory", "variables", "achieve", "acquire",
    "administrate", "affect", "appropriate", "aspects", "assist", "category", "chapter",
    "commission", "community", "complex", "compute", "conclude", "conduct", "consequent",
    "construct", "consume", "credit", "culture", "design", "distinct", "element", "equate",
    "evaluate", "feature", "final", "focus", "impact", "injure", "institute", "invest",
    "item", "journal", "maintain", "normal", "obtain", "participate", "perceive",
    "positive", "potential", "previous", "primary", "purchase", "range", "region",
    "regulate", "relevant", "reside", "resource", "restrict", "secure", "seek",
    "select", "site", "strategy", "survey", "text", "tradition", "transfer", "transport",
    "trend", "version", "welfare", "whereas",
}


def load_academic_word_list(path: Path | None = None) -> set[str]:
    if path is None or not path.exists():
        return set(_DEFAULT_AWL)
    words = {line.strip().lower() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    return words or set(_DEFAULT_AWL)


def extract_lexical_features(
    essay: str,
    awl: set[str] | None = None,
    corpus_word_freq: Counter[str] | None = None,
) -> dict[str, float]:
    """LR bucket: diversity, academic vocabulary, repetition, rare words."""
    awl = awl or _DEFAULT_AWL
    words = [w.lower() for w in _WORD_RE.findall(essay)]
    wc = len(words)
    if wc == 0:
        return {
            "unique_word_count": 0.0,
            "unique_lemma_count": 0.0,
            "academic_word_count": 0.0,
            "academic_word_ratio": 0.0,
            "repeated_word_ratio": 0.0,
            "rare_word_ratio": 0.0,
            "hapax_ratio": 0.0,
        }

    counts = Counter(words)
    unique = len(counts)
    academic = sum(1 for w in words if w in awl)
    repeated = sum(1 for w, c in counts.items() if c > 1)
    hapax = sum(1 for c in counts.values() if c == 1)

    rare = 0
    if corpus_word_freq:
        total = sum(corpus_word_freq.values()) or 1
        for w in set(words):
            if corpus_word_freq.get(w, 0) / total < 0.0001:
                rare += 1
        rare_ratio = rare / unique if unique else 0.0
    else:
        rare_ratio = hapax / wc

    return {
        "unique_word_count": float(unique),
        "unique_lemma_count": float(unique),  # lemma approx without spaCy in batch path
        "academic_word_count": float(academic),
        "academic_word_ratio": float(academic / wc),
        "repeated_word_ratio": float(repeated / unique if unique else 0.0),
        "rare_word_ratio": float(rare_ratio),
        "hapax_ratio": float(hapax / wc),
    }
