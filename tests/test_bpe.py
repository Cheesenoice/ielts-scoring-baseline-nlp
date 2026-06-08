"""Unit tests for Sennrich-style BPE."""

from ielts_essay_scoring.lm.bpe import END_OF_WORD, BPETrainer, train_bpe_toy_corpus


def test_toy_corpus_first_merge_is_we():
    trainer = train_bpe_toy_corpus(num_merges=1)
    assert trainer.merges == [("w", "e")]


def test_toy_corpus_first_three_merges_deterministic():
    trainer = train_bpe_toy_corpus(num_merges=3)
    assert trainer.merges[:3] == [("w", "e"), ("l", "o"), ("lo", "we")]


def test_toy_corpus_full_tokenization_lower():
    trainer = train_bpe_toy_corpus(num_merges=10)
    tokens = trainer.tokenize_word("lower")
    assert "".join(tokens).replace(END_OF_WORD, "") == "lower"


def test_tokenize_word_lowest():
    trainer = train_bpe_toy_corpus(num_merges=10)
    tokens = trainer.tokenize_word("lowest")
    reconstructed = trainer.decode(tokens)
    assert reconstructed == "lowest"


def test_tokenize_sentence():
    trainer = train_bpe_toy_corpus(num_merges=10)
    tokens = trainer.tokenize("lower lowest")
    assert len(tokens) >= 2
    text = trainer.decode(tokens)
    assert "lower" in text and "lowest" in text


def test_merge_count_respected():
    trainer = BPETrainer()
    trainer.train(["aaa", "bbb"], num_merges=2)
    assert len(trainer.merges) <= 2


def test_empty_corpus_no_merges():
    trainer = BPETrainer()
    trainer.train([], num_merges=5)
    assert trainer.merges == []
