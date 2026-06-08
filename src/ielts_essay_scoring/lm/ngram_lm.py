"""N-gram language model with Kneser-Ney smoothing (from scratch)."""

from __future__ import annotations

import math
import pickle
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

BOS = "<s>"
EOS = "</s>"
UNK = "<unk>"


def tokenize(text: str) -> list[str]:
    return text.lower().split()


def _add_boundary(tokens: Sequence[str], order: int) -> list[str]:
    start = ["<s>"] * (order - 1)
    end = ["</s>"]
    return start + list(tokens) + end


@dataclass
class NgramLanguageModel:
    order: int = 3
    discount: float = 0.75
    vocab: set[str] = field(default_factory=set)
    ngram_counts: list[Counter[tuple[str, ...]]] = field(default_factory=list)
    context_counts: list[Counter[tuple[str, ...]]] = field(default_factory=list)
    continuation_counts: Counter[str] = field(default_factory=Counter)
    context_n_unique: list[dict[tuple[str, ...], int]] = field(default_factory=list)
    total_tokens: int = 0

    def _build_context_n_unique(self) -> None:
        """Precompute unique continuation counts per context (Kneser-Ney lambda)."""
        self.context_n_unique = []
        for level in range(self.order):
            counts = self.ngram_counts[level]
            unique: dict[tuple[str, ...], int] = {}
            for ng, cnt in counts.items():
                if cnt <= 0:
                    continue
                ctx = ng[:-1]
                unique[ctx] = unique.get(ctx, 0) + 1
            self.context_n_unique.append(unique)

    def fit(self, corpus: Iterable[str]) -> None:
        self.vocab = {UNK}
        self.ngram_counts = [Counter() for _ in range(self.order)]
        self.context_counts = [Counter() for _ in range(self.order)]
        self.continuation_counts = Counter()
        self.total_tokens = 0

        for doc in corpus:
            tokens = tokenize(doc)
            if not tokens:
                continue
            self.total_tokens += len(tokens)
            self.vocab.update(tokens)
            padded = _add_boundary(tokens, self.order)
            for i in range(len(padded) - self.order + 1):
                ngram = tuple(padded[i : i + self.order])
                context = ngram[:-1]
                word = ngram[-1]
                self.ngram_counts[-1][ngram] += 1
                self.context_counts[-1][context] += 1
                if self.order >= 2:
                    self.continuation_counts[word] += 1

            for k in range(1, self.order):
                sub = _add_boundary(tokens, k + 1)
                for i in range(len(sub) - k):
                    ng = tuple(sub[i : i + k + 1])
                    self.ngram_counts[k - 1][ng] += 1
                    self.context_counts[k - 1][ng[:-1]] += 1
        self._build_context_n_unique()

    def _kn_prob(self, word: str, context: tuple[str, ...], level: int) -> float:
        if level == 0:
            total_cont = sum(self.continuation_counts.values())
            if total_cont == 0:
                return 1.0 / max(len(self.vocab), 1)
            return self.continuation_counts.get(word, 0) / total_cont

        if level >= self.order:
            level = self.order - 1

        ngram = context + (word,)
        counts = self.ngram_counts[level]
        ctx_counts = self.context_counts[level]
        c_ngram = counts.get(ngram, 0)
        c_ctx = ctx_counts.get(context, 0)
        d = self.discount

        if c_ctx == 0:
            if context:
                return self._kn_prob(word, context[1:], level - 1)
            return self._kn_prob(word, (), 0)

        discounted = max(c_ngram - d, 0.0) / c_ctx
        if not getattr(self, "context_n_unique", None):
            self._build_context_n_unique()
        n_unique = self.context_n_unique[level].get(context, 0)
        lam = (d * n_unique) / c_ctx if c_ctx else 0.0
        lower_context = context[1:] if context else ()
        backoff = self._kn_prob(word, lower_context, level - 1)
        return discounted + lam * backoff

    def log_prob(self, text: str) -> float:
        tokens = tokenize(text)
        if not tokens:
            return float("-inf")
        padded = _add_boundary(tokens, self.order)
        total = 0.0
        for i in range(self.order - 1, len(padded)):
            word = padded[i]
            context = tuple(padded[i - self.order + 1 : i])
            w = word if word in self.vocab else UNK
            p = self._kn_prob(w, context, self.order - 1)
            total += math.log(max(p, 1e-12))
        return total

    def perplexity(self, text: str) -> float:
        tokens = tokenize(text)
        if not tokens:
            return float("inf")
        lp = self.log_prob(text)
        return math.exp(-lp / len(tokens))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path: Path) -> NgramLanguageModel:
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj)}")
        if not getattr(obj, "context_n_unique", None):
            obj._build_context_n_unique()
        return obj
