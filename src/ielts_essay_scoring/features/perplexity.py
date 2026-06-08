"""N-gram LM perplexity feature."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

from ielts_essay_scoring.lm.ngram_lm import NgramLanguageModel


def extract_perplexity_features(
    essay: str,
    lm: Optional[NgramLanguageModel] = None,
    lm_path: Optional[Path] = None,
) -> dict[str, float]:
    if lm is None and lm_path is not None and lm_path.exists():
        lm = NgramLanguageModel.load(lm_path)
    if lm is None:
        return {"ngram_log_prob": 0.0, "ngram_perplexity": 0.0}
    lp = lm.log_prob(essay)
    tokens = essay.lower().split()
    if not tokens:
        return {"ngram_log_prob": float("-inf"), "ngram_perplexity": float("inf")}
    ppl = math.exp(-lp / len(tokens))
    return {"ngram_log_prob": float(lp), "ngram_perplexity": float(ppl)}
