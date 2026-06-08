from __future__ import annotations

import pytest

from ielts_essay_scoring.data.label_normalization import (
    decode_half_band,
    encode_half_band,
    normalize_band,
    round_to_half,
)


def test_normalize_band_handles_common_formats() -> None:
    assert normalize_band("6\r") == 6.0
    assert normalize_band("7.5     ") == 7.5
    assert normalize_band("<4") == 3.5


def test_half_band_encoding_roundtrip() -> None:
    assert encode_half_band(6.5) == 13
    assert decode_half_band(13) == 6.5


def test_round_to_half() -> None:
    assert round_to_half(6.24) == 6.0
    assert round_to_half(6.26) == 6.5


def test_invalid_band_raises() -> None:
    with pytest.raises(ValueError):
        normalize_band("unknown")

