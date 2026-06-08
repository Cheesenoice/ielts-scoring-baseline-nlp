"""Tests for src/ielts_essay_scoring/data/splits.py."""
from __future__ import annotations

import pandas as pd
import pytest

from ielts_essay_scoring.data.splits import (
    SplitRatios,
    assert_no_prompt_leakage,
    split_by_prompt,
    split_size_summary,
)


def _make_df(n_prompts: int, essays_per_prompt: int = 3) -> pd.DataFrame:
    rows = []
    for p in range(n_prompts):
        for e in range(essays_per_prompt):
            rows.append({"prompt": f"prompt_{p}", "essay": f"essay_{p}_{e}", "band": 6.0})
    return pd.DataFrame(rows)


def test_split_assigns_train_val_test_columns():
    df = _make_df(20)
    out = split_by_prompt(df, seed=42)
    assert "split" in out.columns
    assert set(out["split"].unique()) <= {"train", "val", "test"}


def test_split_is_deterministic_with_same_seed():
    df = _make_df(20)
    a = split_by_prompt(df, seed=42)
    b = split_by_prompt(df, seed=42)
    pd.testing.assert_series_equal(a["split"], b["split"])


def test_split_no_prompt_appears_in_two_splits():
    df = _make_df(40)
    out = split_by_prompt(df, seed=42)
    assert_no_prompt_leakage(out)


def test_split_size_summary_returns_counts():
    df = _make_df(40)
    out = split_by_prompt(df, seed=42)
    summary = split_size_summary(out)
    assert sum(summary.values()) == len(out)
    assert summary["train"] >= summary["val"]


def test_split_ratios_must_sum_to_one():
    with pytest.raises(ValueError):
        SplitRatios(train=0.7, val=0.1, test=0.1)


def test_split_handles_small_dataset():
    df = _make_df(3, essays_per_prompt=2)
    out = split_by_prompt(df, seed=0)
    # Just ensure no crash; sizes may be skewed because n=3.
    assert len(out) == 6
