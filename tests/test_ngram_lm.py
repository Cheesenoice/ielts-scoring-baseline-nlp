"""Unit tests for n-gram language model."""

import math
from pathlib import Path

import pytest

from ielts_essay_scoring.lm.ngram_lm import NgramLanguageModel, tokenize


CORPUS = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "the cat ran fast",
]


def test_tokenize_lowercase():
    assert tokenize("Hello World") == ["hello", "world"]


def test_fit_builds_vocab():
    lm = NgramLanguageModel(order=3)
    lm.fit(CORPUS)
    assert "cat" in lm.vocab
    assert lm.total_tokens > 0


def test_log_prob_finite_on_training_sentence():
    lm = NgramLanguageModel(order=3, discount=0.75)
    lm.fit(CORPUS)
    lp = lm.log_prob("the cat sat on the mat")
    assert lp < 0.0
    assert math.isfinite(lp)


def test_perplexity_lower_for_seen_than_random():
    lm = NgramLanguageModel(order=2, discount=0.75)
    lm.fit(CORPUS)
    ppl_seen = lm.perplexity("the cat sat")
    ppl_random = lm.perplexity("quantum zebra economics")
    assert ppl_seen < ppl_random


def test_save_and_load_roundtrip(tmp_path: Path):
    lm = NgramLanguageModel(order=2)
    lm.fit(CORPUS)
    path = tmp_path / "lm.pkl"
    lm.save(path)
    loaded = NgramLanguageModel.load(path)
    assert loaded.perplexity("the cat sat") == lm.perplexity("the cat sat")


def test_empty_text_perplexity_inf():
    lm = NgramLanguageModel(order=2)
    lm.fit(CORPUS)
    assert lm.perplexity("") == float("inf")
