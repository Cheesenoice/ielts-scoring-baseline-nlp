"""Prompt↔essay embedding similarity using mean-pooled Word2Vec/GloVe."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from gensim.models import KeyedVectors

from ielts_essay_scoring.embeddings.pooling import cosine_similarity, mean_pool, prompt_coverage


def extract_embedding_similarity_features(
    prompt: str,
    essay: str,
    kv: Optional[KeyedVectors] = None,
    kv_path: Optional[Path] = None,
) -> dict[str, float]:
    if kv is None and kv_path is not None and kv_path.exists():
        kv = KeyedVectors.load(str(kv_path))
    if kv is None:
        return {
            "embedding_cosine_sim": 0.0,
            "embedding_prompt_coverage": 0.0,
        }
    p_vec = mean_pool(prompt, kv)
    e_vec = mean_pool(essay, kv)
    return {
        "embedding_cosine_sim": cosine_similarity(p_vec, e_vec),
        "embedding_prompt_coverage": prompt_coverage(prompt, essay, kv),
    }
