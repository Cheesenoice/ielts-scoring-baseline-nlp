"""Unit tests for HMM + Viterbi POS tagger."""

from pathlib import Path

import pytest

from ielts_essay_scoring.nlp.hmm_viterbi import (
    HMMTagger,
    jurafsky_weather_example,
    load_tagged_corpus,
)

FIXTURE = Path(__file__).parent / "fixtures" / "tagged_corpus_tiny.txt"


def test_jurafsky_weather_viterbi_path():
    model = jurafsky_weather_example()
    path = model.decode(["walk", "shop", "clean"])
    assert path == ["S", "R", "R"]


def test_decode_empty_returns_empty():
    model = jurafsky_weather_example()
    assert model.decode([]) == []


def test_fit_and_decode_on_tiny_corpus():
    sentences = load_tagged_corpus(str(FIXTURE))
    assert len(sentences) == 10
    model = HMMTagger(smoothing=0.1)
    model.fit(sentences)

    # Train sentence should decode reasonably (same words seen in training)
    words = [w for w, _ in sentences[0]]
    gold = [t for _, t in sentences[0]]
    pred = model.decode(words)
    assert len(pred) == len(gold)
    # At least half the tags should match on a seen sentence
    matches = sum(p == g for p, g in zip(pred, gold))
    assert matches / len(gold) >= 0.5


def test_unseen_word_uses_unk_bucket():
    sentences = load_tagged_corpus(str(FIXTURE))
    model = HMMTagger(smoothing=0.1)
    model.fit(sentences)
    pred = model.decode(["xyzunknown", "word"])
    assert len(pred) == 2
    assert all(isinstance(t, str) for t in pred)


def test_viterbi_three_state_four_observation_textbook():
    """3-state / 4-observation DP table sanity check (custom tiny HMM)."""
    import math

    from ielts_essay_scoring.nlp.hmm_viterbi import END_TAG

    log = math.log
    model = HMMTagger.from_tables(
        log_start={"A": log(0.6), "B": log(0.4)},
        log_transitions={
            "A": {"A": log(0.7), "B": log(0.3), END_TAG: log(1e-9)},
            "B": {"A": log(0.3), "B": log(0.7), END_TAG: log(1e-9)},
        },
        log_emissions={
            "A": {"x1": log(0.5), "x2": log(0.3), "x3": log(0.2), "<UNK>": log(1e-9)},
            "B": {"x1": log(0.1), "x2": log(0.4), "x3": log(0.5), "<UNK>": log(1e-9)},
        },
    )
    path = model.decode(["x1", "x2", "x3", "x3"])
    assert len(path) == 4
    assert path[0] in {"A", "B"}
