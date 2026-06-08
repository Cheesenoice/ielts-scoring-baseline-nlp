from __future__ import annotations

import math
import re


def round_to_half(value: float) -> float:
    return round(float(value) * 2) / 2


def normalize_band(raw: object, less_than_4_value: float = 3.5) -> float:
    """Normalize IELTS band labels to a float on the 0.0-9.0 half-band scale."""
    if raw is None:
        raise ValueError("Band is missing")

    text = str(raw).strip()
    if not text:
        raise ValueError("Band is empty")

    if text.startswith("<"):
        return less_than_4_value

    match = re.search(r"\d+(?:\.\d+)?", text)
    if not match:
        raise ValueError(f"Cannot parse band: {raw!r}")

    value = round_to_half(float(match.group(0)))
    if math.isnan(value) or value < 0.0 or value > 9.0:
        raise ValueError(f"Band out of range: {raw!r}")
    return value


def encode_half_band(band: float) -> int:
    """Encode 0.5-step bands as integer classes."""
    normalized = normalize_band(band)
    return int(normalized * 2)


def decode_half_band(label_id: int) -> float:
    value = int(label_id) / 2
    if value < 0.0 or value > 9.0:
        raise ValueError(f"Label id out of range: {label_id!r}")
    return value

