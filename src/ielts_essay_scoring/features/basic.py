from __future__ import annotations

import re

import numpy as np


_WORD_RE = re.compile(r"\b\w+\b")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def extract_basic_text_features(prompt: str, essay: str) -> dict[str, float]:
    """Basic surface features shared across TR/CC/LR/GRA buckets."""
    words = _WORD_RE.findall(essay)
    lower_words = [word.lower() for word in words]
    sentences = [s for s in _SENTENCE_RE.split(essay.strip()) if s]
    prompt_terms = set(word.lower() for word in _WORD_RE.findall(prompt))
    essay_terms = set(lower_words)

    word_count = len(words)
    sentence_count = len(sentences)
    unique_word_count = len(set(lower_words))
    avg_sentence_length = word_count / sentence_count if sentence_count else 0.0
    type_token_ratio = unique_word_count / word_count if word_count else 0.0
    prompt_overlap = len(prompt_terms & essay_terms) / len(prompt_terms) if prompt_terms else 0.0

    sentence_lengths = [len(_WORD_RE.findall(sentence)) for sentence in sentences]

    return {
        "word_count": float(word_count),
        "sentence_count": float(sentence_count),
        "avg_sentence_length": float(avg_sentence_length),
        "sentence_length_std": float(np.std(sentence_lengths)) if sentence_lengths else 0.0,
        "type_token_ratio": float(type_token_ratio),
        "prompt_keyword_overlap": float(prompt_overlap),
        "paragraph_count": float(len([p for p in essay.split("\n") if p.strip()])),
        "comma_count": float(essay.count(",")),
        "semicolon_count": float(essay.count(";")),
    }

