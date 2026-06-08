"""POS-based feature helpers.

Operates on **duck-typed token sequences** so tests can pass tiny mock objects
without loading spaCy. Expected attributes per token:

- ``pos_``  : Universal POS tag (NOUN, VERB, ADJ, ADV, ADP, ...)
- ``tag_``  : Penn Treebank fine tag (NN, NNS, VB, VBZ, MD, ...)
- ``text``  : surface text
- ``lemma_``: lowercase lemma
- ``is_alpha`` (optional): True if alphabetic; if missing, fallback to ``text.isalpha()``.

This separation is the same pattern used in spaCy's own test suite: pure helpers
that consume only the public attributes of ``Token``.

Algorithm notes (for defense):
- POS *ratios* (e.g. NOUN/total) act as a discrete proxy for register and
  lexical sophistication. Academic writing tends toward higher NOUN+ADJ ratios.
- *Nominalizations* (verbs/adjectives turned into nouns: -tion, -ment, -ness,
  -ity) are a classic register marker (Biber 1988). Higher density => more
  academic-like text => often correlates with higher LR/GRA bands.
- Modal verb usage (MD tag: can, could, should, must, may, might) signals
  hedging and stance, both rewarded in CC and TR.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Protocol


class _TokenLike(Protocol):
    text: str
    lemma_: str
    pos_: str
    tag_: str


UNIVERSAL_POS_TAGS = (
    "NOUN",
    "PROPN",
    "VERB",
    "AUX",
    "ADJ",
    "ADV",
    "PRON",
    "DET",
    "ADP",
    "CCONJ",
    "SCONJ",
    "NUM",
    "PART",
    "INTJ",
    "PUNCT",
    "SYM",
    "X",
    "SPACE",
)

NOMINALIZATION_SUFFIXES = ("tion", "ment", "ness", "ity", "ance", "ence", "ship", "hood")


@dataclass(frozen=True)
class PosStats:
    total_alpha_tokens: int
    pos_counts: dict[str, int]
    pos_ratios: dict[str, float]
    modal_count: int
    nominalization_count: int
    nominalization_ratio: float
    content_function_ratio: float


def _is_alpha_token(token: _TokenLike) -> bool:
    is_alpha = getattr(token, "is_alpha", None)
    if is_alpha is None:
        is_alpha = bool(getattr(token, "text", "").isalpha())
    return bool(is_alpha)


def is_nominalization(lemma: str) -> bool:
    """Return True if the lemma ends with a typical nominalization suffix.

    Heuristic only; spaCy doesn't give morphological derivation history, so we
    flag tokens with NOUN POS and a suffix from NOMINALIZATION_SUFFIXES. The
    word is considered a candidate; downstream features can refine.
    """
    if not lemma:
        return False
    lemma = lemma.lower()
    return any(lemma.endswith(suffix) and len(lemma) > len(suffix) + 1 for suffix in NOMINALIZATION_SUFFIXES)


def pos_stats(tokens: Iterable[_TokenLike]) -> PosStats:
    counts: Counter[str] = Counter()
    modal_count = 0
    nominalization_count = 0
    total_alpha = 0

    for tok in tokens:
        if not _is_alpha_token(tok):
            counts[tok.pos_] += 1
            continue
        total_alpha += 1
        counts[tok.pos_] += 1
        if tok.tag_ == "MD":
            modal_count += 1
        if tok.pos_ == "NOUN" and is_nominalization(tok.lemma_):
            nominalization_count += 1

    ratios = {pos: round(counts.get(pos, 0) / total_alpha, 4) if total_alpha > 0 else 0.0 for pos in UNIVERSAL_POS_TAGS}

    content_pos = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
    function_pos = {"DET", "PRON", "ADP", "AUX", "CCONJ", "SCONJ", "PART"}
    content = sum(counts.get(p, 0) for p in content_pos)
    function = sum(counts.get(p, 0) for p in function_pos)
    cfr = round(content / function, 3) if function > 0 else 0.0

    return PosStats(
        total_alpha_tokens=total_alpha,
        pos_counts={pos: counts.get(pos, 0) for pos in UNIVERSAL_POS_TAGS},
        pos_ratios=ratios,
        modal_count=modal_count,
        nominalization_count=nominalization_count,
        nominalization_ratio=round(nominalization_count / total_alpha, 4) if total_alpha > 0 else 0.0,
        content_function_ratio=cfr,
    )
