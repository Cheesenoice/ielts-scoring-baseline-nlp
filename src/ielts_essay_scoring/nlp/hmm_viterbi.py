"""Hidden Markov Model POS tagger with Viterbi decoding (from scratch).

This module is the **educational / from-scratch** path (Phase 3). Production
annotation uses spaCy (Phase 2). The math:

    argmax_{t_1..T} P(t_1..T | w_1..T)
      = argmax prod_t P(w_t | t_t) P(t_t | t_{t-1})

We work in **log space** to avoid underflow and use **add-one smoothing** for
both transition and emission tables so unseen events get non-zero probability.

Reference: Jurafsky & Martin, Speech and Language Processing, Ch. 8 (HMM + Viterbi).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

LOG_ZERO = float("-inf")
START_TAG = "<START>"
END_TAG = "<END>"


def _log(x: float) -> float:
    return math.log(x) if x > 0.0 else LOG_ZERO


@dataclass
class HMMTagger:
    """Bigram HMM tagger trained from (word, tag) sentence pairs."""

    smoothing: float = 1.0
    tags: set[str] = field(default_factory=set)
    vocab: set[str] = field(default_factory=set)
    log_transitions: dict[str, dict[str, float]] = field(default_factory=dict)
    log_emissions: dict[str, dict[str, float]] = field(default_factory=dict)
    log_start: dict[str, float] = field(default_factory=dict)

    def fit(self, tagged_sentences: Iterable[Sequence[tuple[str, str]]]) -> None:
        """Estimate log-probability tables with add-one smoothing."""
        tag_unigrams: Counter[str] = Counter()
        tag_bigrams: Counter[tuple[str, str]] = Counter()
        emissions: Counter[tuple[str, str]] = Counter()
        tag_word_counts: Counter[str] = Counter()

        for sentence in tagged_sentences:
            if not sentence:
                continue
            prev = START_TAG
            for word, tag in sentence:
                self.vocab.add(word)
                self.tags.add(tag)
                tag_unigrams[tag] += 1
                tag_bigrams[(prev, tag)] += 1
                emissions[(tag, word)] += 1
                tag_word_counts[tag] += 1
                prev = tag
            tag_bigrams[(prev, END_TAG)] += 1
            tag_unigrams[END_TAG] += 1

        self.tags.add(START_TAG)
        self.tags.add(END_TAG)

        # Start probabilities P(t_1 | START)
        start_den = sum(tag_bigrams[(START_TAG, t)] for t in self.tags) + self.smoothing * len(self.tags)
        self.log_start = {
            tag: _log((tag_bigrams[(START_TAG, tag)] + self.smoothing) / start_den)
            for tag in self.tags
            if tag not in {START_TAG, END_TAG}
        }

        # Transition P(t_j | t_{j-1})
        self.log_transitions = {}
        for prev in self.tags:
            if prev == END_TAG:
                continue
            denom = sum(tag_bigrams[(prev, nxt)] for nxt in self.tags) + self.smoothing * len(self.tags)
            self.log_transitions[prev] = {
                nxt: _log((tag_bigrams[(prev, nxt)] + self.smoothing) / denom)
                for nxt in self.tags
                if nxt != START_TAG
            }

        # Emission P(w | t)
        vocab_size = max(len(self.vocab), 1)
        self.log_emissions = {}
        for tag in self.tags:
            if tag in {START_TAG, END_TAG}:
                continue
            denom = tag_word_counts[tag] + self.smoothing * (vocab_size + 1)
            self.log_emissions[tag] = {
                word: _log((emissions[(tag, word)] + self.smoothing) / denom)
                for word in self.vocab
            }
            # Unknown word bucket
            self.log_emissions[tag]["<UNK>"] = _log(self.smoothing / denom)

    def _emit_log_prob(self, tag: str, word: str) -> float:
        table = self.log_emissions.get(tag, {})
        return table.get(word, table.get("<UNK>", LOG_ZERO))

    def decode(self, words: Sequence[str]) -> list[str]:
        """Viterbi DP: return the most likely tag sequence for ``words``."""
        if not words:
            return []
        if not self.log_start:
            raise RuntimeError("Call fit() before decode().")

        states = [t for t in self.log_start.keys() if t not in {START_TAG, END_TAG}]
        n = len(words)
        # viterbi[t][tag] = best log prob ending in tag at position t
        viterbi: list[dict[str, float]] = [defaultdict(lambda: LOG_ZERO) for _ in range(n)]
        backpointer: list[dict[str, str]] = [{} for _ in range(n)]

        # t = 0
        for tag in states:
            score = self.log_start.get(tag, LOG_ZERO) + self._emit_log_prob(tag, words[0])
            viterbi[0][tag] = score

        # t = 1 .. n-1
        for t in range(1, n):
            word = words[t]
            for tag in states:
                best_score = LOG_ZERO
                best_prev = states[0]
                for prev in states:
                    score = viterbi[t - 1][prev] + self.log_transitions[prev].get(tag, LOG_ZERO)
                    score += self._emit_log_prob(tag, word)
                    if score > best_score:
                        best_score = score
                        best_prev = prev
                viterbi[t][tag] = best_score
                backpointer[t][tag] = best_prev

        # Best final tag (must transition to END)
        best_last_tag = max(
            states,
            key=lambda tag: viterbi[n - 1][tag] + self.log_transitions[tag].get(END_TAG, LOG_ZERO),
        )

        tags_out = [best_last_tag]
        for t in range(n - 1, 0, -1):
            tags_out.append(backpointer[t][tags_out[-1]])
        tags_out.reverse()
        return tags_out

    @classmethod
    def from_tables(
        cls,
        log_start: dict[str, float],
        log_transitions: dict[str, dict[str, float]],
        log_emissions: dict[str, dict[str, float]],
    ) -> HMMTagger:
        """Build a tagger from pre-specified log-probability tables (for textbook examples)."""
        model = cls(smoothing=0.0)
        model.log_start = log_start
        model.log_transitions = log_transitions
        model.log_emissions = log_emissions
        model.tags = set(log_start.keys()) | {END_TAG, START_TAG}
        for row in log_transitions.values():
            model.tags.update(row.keys())
        for row in log_emissions.values():
            model.vocab.update(k for k in row if k != "<UNK>")
        return model


def load_tagged_corpus(path: str) -> list[list[tuple[str, str]]]:
    """Load one sentence per line, tokens as ``word/TAG``."""
    sentences: list[list[tuple[str, str]]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            tokens: list[tuple[str, str]] = []
            for piece in line.split():
                if "/" not in piece:
                    continue
                word, tag = piece.rsplit("/", 1)
                tokens.append((word, tag))
            if tokens:
                sentences.append(tokens)
    return sentences


def jurafsky_weather_example() -> HMMTagger:
    """Canonical 2-state, 3-observation example from J&M Ch. 8 (weather HMM).

    States: Rainy (R), Sunny (S).
    Observations: walk, shop, clean.
    Expected Viterbi path for [walk, shop, clean]: S, R, R.
    """
    log_start = {"R": _log(0.6), "S": _log(0.4)}
    log_transitions = {
        "R": {"R": _log(0.7), "S": _log(0.3), END_TAG: _log(1e-9)},
        "S": {"R": _log(0.4), "S": _log(0.6), END_TAG: _log(1e-9)},
    }
    log_emissions = {
        "R": {"walk": _log(0.1), "shop": _log(0.4), "clean": _log(0.5), "<UNK>": LOG_ZERO},
        "S": {"walk": _log(0.6), "shop": _log(0.3), "clean": _log(0.1), "<UNK>": LOG_ZERO},
    }
    return HMMTagger.from_tables(log_start, log_transitions, log_emissions)
