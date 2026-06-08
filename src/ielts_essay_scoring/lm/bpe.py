"""Byte-Pair Encoding (BPE) trainer and tokenizer — Sennrich et al. (2016) style.

Algorithm (greedy merge):
1. Represent each word as a sequence of characters + end-of-word marker ``</w>``.
2. Count frequency of adjacent symbol pairs across the corpus.
3. Merge the most frequent pair into a new symbol; on ties, pick lexicographically
   smallest pair (deterministic).
4. Repeat for ``num_merges`` iterations.

This is the **from-scratch** educational implementation. Production subword
tokenization in Phase 9 uses HuggingFace ``tokenizers`` / WordPiece.

Reference: Sennrich, Haddow, Birch — "Neural Machine Translation of Rare Words
with Subword Units" (ACL 2016).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Optional

END_OF_WORD = "</w>"


def _word_to_symbols(word: str) -> list[str]:
    return list(word) + [END_OF_WORD]


def _get_pairs(symbols: list[str]) -> Counter[tuple[str, str]]:
    pairs: Counter[tuple[str, str]] = Counter()
    for i in range(len(symbols) - 1):
        pairs[(symbols[i], symbols[i + 1])] += 1
    return pairs


def _merge_pair(symbols: list[str], pair: tuple[str, str], replacement: str) -> list[str]:
    a, b = pair
    merged: list[str] = []
    i = 0
    while i < len(symbols):
        if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
            merged.append(replacement)
            i += 2
        else:
            merged.append(symbols[i])
            i += 1
    return merged


def _most_frequent_pair(pair_counts: Counter[tuple[str, str]]) -> Optional[tuple[str, str]]:
    if not pair_counts:
        return None
    max_freq = max(pair_counts.values())
    candidates = [p for p, c in pair_counts.items() if c == max_freq]
    return min(candidates)


@dataclass
class BPETrainer:
    """Train and apply BPE merges on a word-level corpus."""

    num_merges: int = 0
    merges: list[tuple[str, str]] = field(default_factory=list)
    vocab: set[str] = field(default_factory=set)
    word_freqs: dict[str, int] = field(default_factory=dict)

    def train(self, corpus: Iterable[str], num_merges: Optional[int] = None) -> None:
        """Train BPE merges from an iterable of whitespace-tokenized words."""
        if num_merges is not None:
            self.num_merges = num_merges

        self.word_freqs = Counter(corpus)
        # word -> list of symbols
        splits: dict[str, list[str]] = {
            word: _word_to_symbols(word) for word in self.word_freqs
        }
        self.vocab = {ch for word in self.word_freqs for ch in word}
        self.vocab.add(END_OF_WORD)
        self.merges = []

        for _ in range(self.num_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for word, freq in self.word_freqs.items():
                pairs = _get_pairs(splits[word])
                for pair, count in pairs.items():
                    pair_counts[pair] += count * freq

            best = _most_frequent_pair(pair_counts)
            if best is None:
                break

            a, b = best
            replacement = a + b
            self.merges.append(best)
            self.vocab.add(replacement)

            for word in self.word_freqs:
                splits[word] = _merge_pair(splits[word], best, replacement)

    def tokenize_word(self, word: str) -> list[str]:
        """Apply learned merges to a single word (longest-merge-first order)."""
        symbols = _word_to_symbols(word)
        for a, b in self.merges:
            replacement = a + b
            symbols = _merge_pair(symbols, (a, b), replacement)
        return symbols

    def tokenize(self, text: str) -> list[str]:
        """Tokenize whitespace-separated text into BPE subword tokens."""
        return [tok for word in text.split() for tok in self.tokenize_word(word)]

    def encode(self, text: str) -> list[str]:
        """Alias for ``tokenize``."""
        return self.tokenize(text)

    def decode(self, tokens: Iterable[str]) -> str:
        """Reconstruct text from BPE tokens (best-effort)."""
        out: list[str] = []
        for tok in tokens:
            if tok.endswith(END_OF_WORD):
                out.append(tok[: -len(END_OF_WORD)])
                out.append(" ")
            else:
                out.append(tok)
        return "".join(out).strip()


def train_bpe_toy_corpus(num_merges: int = 10) -> BPETrainer:
    """Canonical Sennrich toy corpus: lower, lowest, newer, widest."""
    trainer = BPETrainer()
    trainer.train(["lower", "lowest", "newer", "widest"], num_merges=num_merges)
    return trainer
