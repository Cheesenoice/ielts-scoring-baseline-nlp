"""Embedding evaluation helpers: analogies and nearest neighbors."""

from __future__ import annotations

from dataclasses import dataclass

from gensim.models import KeyedVectors

# Small analogy set (works better on GloVe than tiny IELTS Word2Vec)
DEFAULT_ANALOGIES: list[tuple[str, str, str, str]] = [
    ("paris", "france", "tokyo", "japan"),
    ("king", "man", "woman", "queen"),
    ("big", "bigger", "small", "smaller"),
    ("good", "better", "bad", "worse"),
    ("student", "school", "patient", "hospital"),
    ("computer", "keyboard", "phone", "screen"),
]


@dataclass
class AnalogyResult:
    question: tuple[str, str, str, str]
    predicted: str | None
    expected: str
    correct: bool


def nearest_word(kv: KeyedVectors, positive: list[str], negative: list[str], topn: int = 1) -> list[str]:
    if not all(w in kv for w in positive + negative):
        return []
    matches = kv.most_similar(positive=positive, negative=negative, topn=topn)
    return [w for w, _ in matches]


def evaluate_analogies(
    kv: KeyedVectors,
    analogies: list[tuple[str, str, str, str]] | None = None,
    topn: int = 5,
) -> tuple[float, list[AnalogyResult]]:
    analogies = analogies or DEFAULT_ANALOGIES
    results: list[AnalogyResult] = []
    for a, b, c, expected in analogies:
        if not all(w in kv for w in (a, b, c, expected)):
            results.append(AnalogyResult((a, b, c, expected), None, expected, False))
            continue
        preds = nearest_word(kv, positive=[c, b], negative=[a], topn=topn)
        predicted = preds[0] if preds else None
        correct = expected in preds
        results.append(AnalogyResult((a, b, c, expected), predicted, expected, correct))
    acc = sum(r.correct for r in results) / len(results) if results else 0.0
    return acc, results


def nearest_neighbors(kv: KeyedVectors, word: str, topn: int = 10) -> list[tuple[str, float]]:
    if word not in kv:
        return []
    return kv.most_similar(word, topn=topn)
