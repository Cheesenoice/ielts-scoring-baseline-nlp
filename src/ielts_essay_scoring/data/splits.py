"""Prompt-grouped train/val/test split for AES.

We deliberately split by `prompt` (not by row) to avoid topic leakage. Two essays sharing
the same prompt would otherwise leak topic-specific phrasing into the model and inflate
test metrics. The split is deterministic given a seed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitRatios:
    train: float = 0.8
    val: float = 0.1
    test: float = 0.1

    def __post_init__(self) -> None:
        total = self.train + self.val + self.test
        if not 0.999 <= total <= 1.001:
            raise ValueError(f"Ratios must sum to 1.0, got {total}")


def split_by_prompt(
    df: pd.DataFrame,
    ratios: SplitRatios = SplitRatios(),
    seed: int = 42,
    prompt_column: str = "prompt",
) -> pd.DataFrame:
    """Assign a `split` column ∈ {train, val, test} grouped by prompt.

    Algorithm:
        1. Collect unique prompts.
        2. Shuffle deterministically by `seed`.
        3. Assign each prompt to train/val/test based on cumulative ratio.
        4. Broadcast prompt → split back to every row.
    """
    if prompt_column not in df.columns:
        raise ValueError(f"Missing column: {prompt_column!r}")

    unique_prompts = (
        df[prompt_column].fillna("").astype(str).drop_duplicates().sort_values().tolist()
    )
    rng = np.random.default_rng(seed)
    permuted = rng.permutation(len(unique_prompts))
    n = len(unique_prompts)
    n_train = int(n * ratios.train)
    n_val = int(n * ratios.val)

    assignment: dict[str, str] = {}
    for idx, perm in enumerate(permuted):
        prompt = unique_prompts[perm]
        if idx < n_train:
            assignment[prompt] = "train"
        elif idx < n_train + n_val:
            assignment[prompt] = "val"
        else:
            assignment[prompt] = "test"

    out = df.copy()
    out["split"] = out[prompt_column].fillna("").astype(str).map(assignment)
    return out


def assert_no_prompt_leakage(df: pd.DataFrame, prompt_column: str = "prompt") -> None:
    """Raise if any prompt appears in more than one split."""
    grouped = df.groupby(prompt_column)["split"].nunique()
    leaks = grouped[grouped > 1]
    if not leaks.empty:
        raise AssertionError(
            f"Prompt leakage detected across splits for {len(leaks)} prompts: "
            f"{leaks.index.tolist()[:5]}..."
        )


def split_size_summary(df: pd.DataFrame) -> dict[str, int]:
    if "split" not in df.columns:
        raise ValueError("Run split_by_prompt() first.")
    return df["split"].value_counts().to_dict()
