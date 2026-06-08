"""Mean/max/IDF-weighted pooling over word vectors."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from gensim.models import KeyedVectors

from ielts_essay_scoring.embeddings.tokenize import tokenize_for_embedding


def _known_vectors(tokens: Sequence[str], kv: KeyedVectors) -> list[np.ndarray]:
    known = [w for w in tokens if w in kv]
    if not known:
        return []
    return [kv[w] for w in known]


def _stack_vectors(tokens: Sequence[str], kv: KeyedVectors) -> np.ndarray | None:
    known = [w for w in tokens if w in kv]
    if not known:
        return None
    return kv[known]


def mean_pool(text: str, kv: KeyedVectors) -> np.ndarray:
    mat = _stack_vectors(tokenize_for_embedding(text), kv)
    if mat is None:
        return np.zeros(kv.vector_size, dtype=np.float32)
    return np.mean(mat, axis=0).astype(np.float32)


def max_pool(text: str, kv: KeyedVectors) -> np.ndarray:
    vecs = _known_vectors(tokenize_for_embedding(text), kv)
    if not vecs:
        return np.zeros(kv.vector_size, dtype=np.float32)
    return np.max(vecs, axis=0).astype(np.float32)


def idf_weighted_mean_pool(
    text: str,
    kv: KeyedVectors,
    idf_weights: Mapping[str, float],
) -> np.ndarray:
    tokens = [w for w in tokenize_for_embedding(text) if w in kv]
    if not tokens:
        return np.zeros(kv.vector_size, dtype=np.float32)
    weights = np.array([idf_weights.get(w, 1.0) for w in tokens], dtype=np.float32)
    vecs = np.stack([kv[w] for w in tokens], axis=0)
    total = float(weights.sum())
    if total <= 0:
        return np.mean(vecs, axis=0).astype(np.float32)
    return (vecs * weights[:, None]).sum(axis=0) / total


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def prompt_coverage(prompt: str, essay: str, kv: KeyedVectors) -> float:
    """Fraction of prompt content words that appear in essay embedding support."""
    prompt_tokens = set(tokenize_for_embedding(prompt))
    essay_tokens = set(tokenize_for_embedding(essay))
    if not prompt_tokens:
        return 0.0
    covered = sum(1 for w in prompt_tokens if w in essay_tokens)
    return covered / len(prompt_tokens)


def oov_rate(texts: Sequence[str], kv: KeyedVectors) -> float:
    total = 0
    oov = 0
    for text in texts:
        for w in tokenize_for_embedding(text):
            total += 1
            if w not in kv:
                oov += 1
    return oov / total if total else 0.0


def build_idf_weights(texts: Sequence[str]) -> dict[str, float]:
    """Smooth IDF from a reference corpus (train split)."""
    import math
    from collections import Counter

    n = len(texts)
    df: Counter[str] = Counter()
    for text in texts:
        df.update(set(tokenize_for_embedding(text)))
    return {term: math.log((n + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}
