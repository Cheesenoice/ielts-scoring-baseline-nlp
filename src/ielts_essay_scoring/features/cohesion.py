"""Coherence & Cohesion (CC) features."""

from __future__ import annotations

import re
from typing import Optional

from gensim.models import KeyedVectors

from ielts_essay_scoring.embeddings.pooling import cosine_similarity, mean_pool
from ielts_essay_scoring.embeddings.tokenize import sentences_from_text
from ielts_essay_scoring.nlp.discourse import discourse_stats

_WORD_RE = re.compile(r"\b\w+\b")


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b) if (a | b) else 0.0


def extract_cohesion_features(
    essay: str,
    annotation: dict | None = None,
    kv: Optional[KeyedVectors] = None,
) -> dict[str, float]:
    """CC bucket: paragraphs, discourse markers, sentence similarity."""
    paragraphs = [p for p in essay.split("\n") if p.strip()]
    para_count = len(paragraphs) or 1
    para_lengths = [len(_WORD_RE.findall(p)) for p in paragraphs] or [0]
    avg_para_len = sum(para_lengths) / para_count

    disc = discourse_stats(essay)
    by_fn = disc.by_function
    transition_diversity = float(sum(1 for v in by_fn.values() if v > 0))

    sentences = sentences_from_text(essay)
    sims: list[float] = []
    if kv is not None and len(sentences) >= 2:
        for i in range(len(sentences) - 1):
            a = mean_pool(sentences[i], kv)
            b = mean_pool(sentences[i + 1], kv)
            sims.append(cosine_similarity(a, b))
    else:
        for i in range(len(sentences) - 1):
            a = set(w.lower() for w in _WORD_RE.findall(sentences[i]))
            b = set(w.lower() for w in _WORD_RE.findall(sentences[i + 1]))
            sims.append(_jaccard(a, b))
    sent_sim = sum(sims) / len(sims) if sims else 0.0

    if annotation and "discourse_stats" in annotation:
        ds = annotation["discourse_stats"]
        disc_total = float(ds.get("total_markers", disc.total_markers))
        disc_unique = float(ds.get("unique_markers", disc.unique_markers))
        disc_density = float(ds.get("density_per_100_words", disc.density_per_100_words))
    else:
        disc_total = float(disc.total_markers)
        disc_unique = float(disc.unique_markers)
        disc_density = float(disc.density_per_100_words)

    return {
        "avg_paragraph_length": float(avg_para_len),
        "discourse_marker_count": disc_total,
        "discourse_unique_count": disc_unique,
        "discourse_density": disc_density,
        "transition_diversity": transition_diversity,
        "sentence_to_sentence_similarity": float(sent_sim),
    }
