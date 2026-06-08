"""Tests for src/ielts_essay_scoring/data/cleaning.py."""
from __future__ import annotations

import pandas as pd

from ielts_essay_scoring.data.cleaning import (
    clean_dataframe,
    deduplicate_essays,
    filter_min_words,
    is_valid_essay,
    light_clean_text,
)


def test_light_clean_normalizes_newlines_and_whitespace():
    text = "  In modern society,\r\nmany student think...\n\nHowever,  I  believes...  "
    cleaned = light_clean_text(text)
    assert cleaned == "In modern society,\nmany student think...\nHowever, I believes..."


def test_light_clean_preserves_learner_errors():
    text = "many student think    I believes it help"
    cleaned = light_clean_text(text)
    assert "many student" in cleaned
    assert "I believes" in cleaned
    assert "it help" in cleaned


def test_is_valid_essay_min_words_threshold():
    short = "Hello world this is short."
    long_enough = " ".join(["word"] * 25)
    assert not is_valid_essay(short, min_words=20)
    assert is_valid_essay(long_enough, min_words=20)


def test_clean_dataframe_applies_to_prompt_and_essay():
    df = pd.DataFrame(
        [
            {"prompt": "  Some prompt\r\n", "essay": "  Some essay\r\n"},
        ]
    )
    out = clean_dataframe(df)
    assert out.loc[0, "prompt"] == "Some prompt"
    assert out.loc[0, "essay"] == "Some essay"


def test_filter_min_words_drops_short_essays():
    df = pd.DataFrame(
        [
            {"essay": "short essay"},
            {"essay": " ".join(["word"] * 30)},
        ]
    )
    out = filter_min_words(df, min_words=20)
    assert len(out) == 1
    assert out.loc[0, "essay"].startswith("word word")


def test_deduplicate_removes_exact_dupes_only():
    df = pd.DataFrame(
        [
            {"prompt": "p1", "essay": "e1"},
            {"prompt": "p1", "essay": "e1"},
            {"prompt": "p1", "essay": "e2"},
            {"prompt": "p2", "essay": "e1"},
        ]
    )
    out = deduplicate_essays(df)
    assert len(out) == 3
