"""Tests for src/ielts_essay_scoring/data/loaders.py canonical schema mapping."""
from __future__ import annotations

import pandas as pd
import pytest

from ielts_essay_scoring.data.loaders import (
    CANONICAL_COLUMNS,
    load_huggingface_ielts,
    load_kaggle_raw_ielts,
)


def _write_csv(tmp_path, name, df):
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path


def test_huggingface_loader_maps_evaluation_to_raw_evaluation(tmp_path):
    df = pd.DataFrame(
        [
            {
                "prompt": "Some people think...",
                "essay": "In modern society, many student think...",
                "evaluation": "## Task Response: ...",
                "band": "6.5",
            }
        ]
    )
    path = _write_csv(tmp_path, "hf.csv", df)
    out = load_huggingface_ielts(path)

    assert list(out.columns) == CANONICAL_COLUMNS
    assert out.loc[0, "source"] == "huggingface_ielts"
    assert out.loc[0, "raw_evaluation"] == "## Task Response: ..."
    # pandas may infer band as float or keep as str; the loader does not normalize.
    assert float(out.loc[0, "band"]) == 6.5
    assert len(out.loc[0, "id"]) == 16


def test_huggingface_loader_rejects_missing_columns(tmp_path):
    df = pd.DataFrame([{"prompt": "p", "essay": "e"}])
    path = _write_csv(tmp_path, "bad.csv", df)
    with pytest.raises(ValueError, match="missing columns"):
        load_huggingface_ielts(path)


def test_kaggle_loader_renames_title_text_overall(tmp_path):
    df = pd.DataFrame(
        [
            {
                "title": "Some prompt",
                "text": "An essay text here at least twenty words long.",
                "overall_score": 5.5,
                "vocabulary_level": "B2",
            }
        ]
    )
    path = _write_csv(tmp_path, "kaggle.csv", df)
    out = load_kaggle_raw_ielts(path)

    assert list(out.columns) == CANONICAL_COLUMNS
    assert out.loc[0, "source"] == "kaggle_raw_ielts"
    assert out.loc[0, "prompt"] == "Some prompt"
    assert out.loc[0, "essay"] == "An essay text here at least twenty words long."


def test_stable_id_is_deterministic_per_content(tmp_path):
    df = pd.DataFrame(
        [
            {"prompt": "p1", "essay": "e1", "evaluation": None, "band": 6},
            {"prompt": "p1", "essay": "e1", "evaluation": None, "band": 6},
        ]
    )
    path = _write_csv(tmp_path, "hf2.csv", df)
    out = load_huggingface_ielts(path)
    assert out.loc[0, "id"] == out.loc[1, "id"]


def test_stable_id_differs_across_sources(tmp_path):
    hf_df = pd.DataFrame([{"prompt": "p", "essay": "e", "evaluation": None, "band": 6}])
    kaggle_df = pd.DataFrame([{"title": "p", "text": "e", "overall_score": 6}])
    hf_path = _write_csv(tmp_path, "hf3.csv", hf_df)
    kaggle_path = _write_csv(tmp_path, "kaggle3.csv", kaggle_df)
    hf_out = load_huggingface_ielts(hf_path)
    kaggle_out = load_kaggle_raw_ielts(kaggle_path)
    assert hf_out.loc[0, "id"] != kaggle_out.loc[0, "id"]
