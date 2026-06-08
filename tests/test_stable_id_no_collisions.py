"""Regression test: stable_id must not collide on near-duplicate essays.

Phase 2 discovered 28 collisions in the chillies HF corpus because the
original implementation hashed only ``prompt[:100]`` + ``essay[:200]``. This
test pins the new full-content hash so that bug cannot return.
"""

from ielts_essay_scoring.data.loaders import _stable_id


def test_near_duplicate_essays_do_not_collide():
    # Same prompt + same opening 200 chars, different middle/ending
    prompt = "Some people think that the government should fund the arts." * 5
    open_ = "Many people agree that art is important." + ("x" * 200)
    essay_a = open_ + " First, art makes us happy."
    essay_b = open_ + " First, art is essential for culture."

    assert _stable_id("hf", prompt, essay_a) != _stable_id("hf", prompt, essay_b)


def test_identical_content_gives_same_id():
    prompt = "Some people think that the government should fund the arts."
    essay = "Many people agree that art is important." * 10
    a = _stable_id("hf", prompt, essay)
    b = _stable_id("hf", prompt, essay)
    assert a == b
    assert len(a) == 16


def test_different_source_gives_different_id():
    prompt = "test prompt"
    essay = "test essay" * 50
    a = _stable_id("hf", prompt, essay)
    b = _stable_id("kaggle", prompt, essay)
    assert a != b
