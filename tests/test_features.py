"""Unit tests for Phase 4 feature extraction."""

from pathlib import Path

from ielts_essay_scoring.features.basic import extract_basic_text_features
from ielts_essay_scoring.features.build_features import extract_all_features
from ielts_essay_scoring.features.cohesion import extract_cohesion_features
from ielts_essay_scoring.features.grammar import extract_gra_features, extract_tr_features
from ielts_essay_scoring.features.lexical import extract_lexical_features, load_academic_word_list
from ielts_essay_scoring.lm.ngram_lm import NgramLanguageModel

PROMPT = "Some people think technology improves education. Discuss both views."
ESSAY = (
    "Many people believe that technology improves education. "
    "Research shows online learning helps students. "
    "For example, digital tools assist learners. "
    "In conclusion, technology has both benefits and drawbacks."
)

ANNOTATION = {
    "word_count": 20,
    "grammar_stats": {"total_errors": 2, "error_rate_per_100_words": 10.0},
    "dep_stats": {
        "max_tree_depth": 4,
        "avg_tree_depth": 2.5,
        "num_subordinate_clauses": 1,
        "subordinate_per_sentence": 0.5,
        "complex_sentence_ratio": 0.5,
        "num_passive": 0,
    },
    "pos_stats": {
        "modal_count": 1,
        "nominalization_ratio": 0.05,
        "pos_ratios": {"NOUN": 0.3, "VERB": 0.2, "ADJ": 0.1, "ADV": 0.05},
        "content_function_ratio": 1.2,
    },
    "discourse_stats": {
        "total_markers": 2,
        "unique_markers": 2,
        "density_per_100_words": 10.0,
        "by_function": {"example": 1, "conclusion": 1},
    },
}


def test_basic_word_count():
    feats = extract_basic_text_features(PROMPT, ESSAY)
    assert feats["word_count"] >= 20.0
    assert feats["paragraph_count"] == 1.0
    assert 0.0 <= feats["prompt_keyword_overlap"] <= 1.0


def test_tr_markers_detected():
    feats = extract_tr_features(ESSAY)
    assert feats["example_marker_count"] >= 1.0
    assert feats["has_conclusion"] == 1.0


def test_lexical_academic_words():
    awl = load_academic_word_list(Path("tests/fixtures/academic_word_list.txt"))
    feats = extract_lexical_features(ESSAY, awl=awl)
    assert feats["academic_word_count"] >= 1.0
    assert 0.0 < feats["academic_word_ratio"] <= 1.0


def test_cohesion_discourse():
    feats = extract_cohesion_features(ESSAY, ANNOTATION)
    assert feats["discourse_marker_count"] >= 2.0
    assert feats["transition_diversity"] >= 1.0


def test_gra_from_annotation():
    feats = extract_gra_features(ESSAY, ANNOTATION)
    assert feats["grammar_errors_per_100_words"] == 10.0
    assert feats["max_tree_depth"] == 4.0
    assert feats["noun_ratio"] == 0.3


def test_all_features_count_at_least_35():
    lm = NgramLanguageModel(order=2)
    lm.fit(["technology improves education for students"])
    feats = extract_all_features(PROMPT, ESSAY, ANNOTATION, lm=lm)
    assert len(feats) >= 35
    assert "ngram_perplexity" in feats
    assert "embedding_cosine_sim" in feats
    assert feats["embedding_cosine_sim"] == 0.0
