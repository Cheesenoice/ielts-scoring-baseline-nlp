"""Merge all feature families into one flat dict per essay."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Optional

from gensim.models import KeyedVectors

from ielts_essay_scoring.features.basic import extract_basic_text_features
from ielts_essay_scoring.features.cohesion import extract_cohesion_features
from ielts_essay_scoring.features.embedding_similarity import extract_embedding_similarity_features
from ielts_essay_scoring.features.grammar import extract_gra_features, extract_tr_features
from ielts_essay_scoring.features.lexical import extract_lexical_features, load_academic_word_list
from ielts_essay_scoring.features.perplexity import extract_perplexity_features
from ielts_essay_scoring.lm.ngram_lm import NgramLanguageModel


def extract_all_features(
    prompt: str,
    essay: str,
    annotation: dict | None = None,
    lm: Optional[NgramLanguageModel] = None,
    lm_path: Optional[Path] = None,
    awl_path: Optional[Path] = None,
    corpus_word_freq: Counter[str] | None = None,
    kv: Optional[KeyedVectors] = None,
    kv_path: Optional[Path] = None,
) -> dict[str, float]:
    """Extract ~40 numeric features mapped to IELTS TR/CC/LR/GRA rubric buckets."""
    awl = load_academic_word_list(awl_path)
    out: dict[str, float] = {}
    out.update(extract_basic_text_features(prompt, essay))
    out.update(extract_tr_features(essay))
    out.update(extract_cohesion_features(essay, annotation, kv=kv))
    out.update(extract_lexical_features(essay, awl=awl, corpus_word_freq=corpus_word_freq))
    out.update(extract_gra_features(essay, annotation))
    out.update(extract_perplexity_features(essay, lm=lm, lm_path=lm_path))
    out.update(extract_embedding_similarity_features(prompt, essay, kv=kv, kv_path=kv_path))
    return out
