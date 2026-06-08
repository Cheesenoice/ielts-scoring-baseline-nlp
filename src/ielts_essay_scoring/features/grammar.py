"""Task Response (TR) + Grammatical Range & Accuracy (GRA) features."""

from __future__ import annotations

import re

_ARGUMENT_MARKERS = (
    "i believe", "in my opinion", "i think", "i agree", "i disagree",
    "from my perspective", "it is argued", "some people think",
)
_EXAMPLE_MARKERS = (
    "for example", "for instance", "such as", "namely", "to illustrate",
)
_CONCLUSION_MARKERS = (
    "in conclusion", "to sum up", "to summarise", "to summarize",
    "in summary", "overall", "to conclude",
)
_INTRO_MARKERS = (
    "this essay", "in this essay", "will discuss", "will examine",
    "the following", "this paper",
)


def _count_phrases(text: str, phrases: tuple[str, ...]) -> int:
    lower = text.lower()
    return sum(lower.count(p) for p in phrases)


def extract_tr_features(essay: str) -> dict[str, float]:
    """TR bucket: argument/example markers, intro/conclusion presence."""
    lower = essay.lower()
    paragraphs = [p.strip() for p in essay.split("\n") if p.strip()]
    first_para = paragraphs[0].lower() if paragraphs else lower[:200]
    last_para = paragraphs[-1].lower() if paragraphs else lower[-200:]

    has_intro = float(
        any(m in first_para for m in _INTRO_MARKERS)
        or _count_phrases(first_para, ("discuss", "examine", "argue")) > 0
    )
    has_conclusion = float(
        any(m in last_para for m in _CONCLUSION_MARKERS)
        or any(m in lower for m in _CONCLUSION_MARKERS)
    )

    return {
        "argument_marker_count": float(_count_phrases(essay, _ARGUMENT_MARKERS)),
        "example_marker_count": float(_count_phrases(essay, _EXAMPLE_MARKERS)),
        "has_introduction": has_intro,
        "has_conclusion": has_conclusion,
    }


def extract_gra_features(
    essay: str,
    annotation: dict | None = None,
) -> dict[str, float]:
    """GRA bucket: grammar errors + syntactic complexity from annotations."""
    word_count = float(annotation.get("word_count", 0)) if annotation else 0.0
    if word_count <= 0:
        word_count = float(len(re.findall(r"\b\w+\b", essay)))

    if annotation:
        gs = annotation.get("grammar_stats", {})
        dep = annotation.get("dep_stats", {})
        pos = annotation.get("pos_stats", {})
        err = float(gs.get("total_errors", 0))
        err_rate = float(gs.get("error_rate_per_100_words", 0.0))
        if err_rate == 0.0 and word_count > 0:
            err_rate = err / word_count * 100.0
        return {
            "grammar_error_count": err,
            "grammar_errors_per_100_words": err_rate,
            "max_tree_depth": float(dep.get("max_tree_depth", 0)),
            "avg_tree_depth": float(dep.get("avg_tree_depth", 0)),
            "subordinate_clause_count": float(dep.get("num_subordinate_clauses", 0)),
            "subordinate_per_sentence": float(dep.get("subordinate_per_sentence", 0)),
            "complex_sentence_ratio": float(dep.get("complex_sentence_ratio", 0)),
            "num_passive": float(dep.get("num_passive", 0)),
            "modal_count": float(pos.get("modal_count", 0)),
            "nominalization_ratio": float(pos.get("nominalization_ratio", 0)),
            "noun_ratio": float(pos.get("pos_ratios", {}).get("NOUN", 0)),
            "verb_ratio": float(pos.get("pos_ratios", {}).get("VERB", 0)),
            "adj_ratio": float(pos.get("pos_ratios", {}).get("ADJ", 0)),
            "adv_ratio": float(pos.get("pos_ratios", {}).get("ADV", 0)),
            "content_function_ratio": float(pos.get("content_function_ratio", 0)),
        }

    return {
        "grammar_error_count": 0.0,
        "grammar_errors_per_100_words": 0.0,
        "max_tree_depth": 0.0,
        "avg_tree_depth": 0.0,
        "subordinate_clause_count": 0.0,
        "subordinate_per_sentence": 0.0,
        "complex_sentence_ratio": 0.0,
        "num_passive": 0.0,
        "modal_count": 0.0,
        "nominalization_ratio": 0.0,
        "noun_ratio": 0.0,
        "verb_ratio": 0.0,
        "adj_ratio": 0.0,
        "adv_ratio": 0.0,
        "content_function_ratio": 0.0,
    }
