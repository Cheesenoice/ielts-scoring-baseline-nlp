"""Gensim Word2Vec skip-gram trainer for IELTS corpus."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from gensim.models import KeyedVectors, Word2Vec

from ielts_essay_scoring.embeddings.tokenize import tokenize_for_embedding


def corpus_token_iterator(texts: Iterable[str]):
    for text in texts:
        tokens = tokenize_for_embedding(text)
        if tokens:
            yield tokens


def train_word2vec(
    texts: Iterable[str],
    *,
    vector_size: int = 300,
    window: int = 5,
    min_count: int = 3,
    negative: int = 10,
    epochs: int = 5,
    workers: int = 4,
    seed: int = 42,
) -> Word2Vec:
    """Train skip-gram Word2Vec with negative sampling."""
    sentences = [tokenize_for_embedding(t) for t in texts]
    sentences = [s for s in sentences if s]
    model = Word2Vec(
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=1,
        negative=negative,
        workers=workers,
        seed=seed,
    )
    model.build_vocab(sentences)
    model.train(sentences, total_examples=model.corpus_count, epochs=epochs)
    return model


def save_keyed_vectors(model: Word2Vec, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.wv.save(str(path))


def load_keyed_vectors(path: Path) -> KeyedVectors:
    return KeyedVectors.load(str(path))
