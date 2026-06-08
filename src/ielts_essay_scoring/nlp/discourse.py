"""Discourse marker detection for IELTS Coherence & Cohesion analysis.

Pure-python module (no spaCy / NLTK dependency) so unit tests run fast without
model downloads. Markers are curated from:
- IELTS Cambridge book 12-18 sample band-9 essays.
- Halliday & Hasan (1976) "Cohesion in English" — taxonomy of cohesive devices.
- IELTS public band descriptors for Coherence and Cohesion (criterion CC).

The grouping by FUNCTION (addition, contrast, cause-effect, conclusion, example,
sequence, concession, emphasis) maps directly to the CC rubric, which evaluates
"a range of cohesive devices ... appropriately, although there may be some
under/over-use". Counting per-function diversity is what we want for CC features.

Algorithmic note (for the report):
- Multi-word markers ("on the other hand", "in conclusion") need order-preserving
  longest-match-first matching to avoid double-counting overlapping markers.
- Case-insensitive; sentence-initial markers are the most common pattern.
- Regex `\\b` word boundaries are used so "however" inside "howevernsense" would
  not match (defensive).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

DISCOURSE_MARKERS: dict[str, list[str]] = {
    "addition": [
        "also",
        "furthermore",
        "moreover",
        "in addition",
        "additionally",
        "besides",
        "what is more",
        "what's more",
        "as well as",
        "not only",
    ],
    "contrast": [
        "however",
        "on the other hand",
        "in contrast",
        "by contrast",
        "nevertheless",
        "nonetheless",
        "although",
        "even though",
        "though",
        "despite",
        "in spite of",
        "whereas",
        "while",
        "conversely",
        "on the contrary",
        "yet",
    ],
    "cause_effect": [
        "therefore",
        "thus",
        "hence",
        "consequently",
        "as a result",
        "accordingly",
        "due to",
        "owing to",
        "because of",
        "so that",
        "for this reason",
    ],
    "conclusion": [
        "in conclusion",
        "to sum up",
        "to summarise",
        "to summarize",
        "in summary",
        "overall",
        "to conclude",
        "in short",
        "all in all",
        "all things considered",
    ],
    "example": [
        "for example",
        "for instance",
        "such as",
        "namely",
        "specifically",
        "in particular",
        "particularly",
        "to illustrate",
        "as an illustration",
    ],
    "sequence": [
        "firstly",
        "first of all",
        "to begin with",
        "secondly",
        "thirdly",
        "next",
        "then",
        "afterwards",
        "subsequently",
        "meanwhile",
        "finally",
        "lastly",
        "in the first place",
    ],
    "concession": [
        "admittedly",
        "granted",
        "of course",
        "naturally",
        "it is true that",
    ],
    "emphasis": [
        "indeed",
        "in fact",
        "clearly",
        "certainly",
        "obviously",
        "undoubtedly",
        "without a doubt",
        "above all",
    ],
}

ALL_MARKERS: list[tuple[str, str]] = sorted(
    [(marker, function) for function, markers in DISCOURSE_MARKERS.items() for marker in markers],
    key=lambda x: -len(x[0]),
)


@dataclass(frozen=True)
class DiscourseStats:
    total_markers: int
    unique_markers: int
    by_function: dict[str, int]
    by_marker: dict[str, int]
    density_per_100_words: float


def _build_pattern() -> re.Pattern[str]:
    parts = [re.escape(marker) for marker, _ in ALL_MARKERS]
    return re.compile(r"(?<![A-Za-z])(" + "|".join(parts) + r")(?![A-Za-z])", re.IGNORECASE)


_PATTERN = _build_pattern()
_MARKER_TO_FUNCTION = {marker: fn for marker, fn in ALL_MARKERS}


def find_markers(text: str) -> list[tuple[str, str, int]]:
    """Return list of (marker, function, position) tuples (longest-match-first non-overlapping)."""
    matches: list[tuple[str, str, int]] = []
    for m in _PATTERN.finditer(text):
        marker = m.group(1).lower()
        function = _MARKER_TO_FUNCTION.get(marker)
        if function is None:
            continue
        matches.append((marker, function, m.start()))
    return matches


def discourse_stats(text: str) -> DiscourseStats:
    """Aggregate discourse marker statistics for one essay."""
    matches = find_markers(text)
    by_marker = Counter(m for m, _, _ in matches)
    by_function: Counter[str] = Counter()
    for _, fn, _ in matches:
        by_function[fn] += 1

    word_count = len(re.findall(r"\b\w+\b", text))
    density = (len(matches) / word_count * 100.0) if word_count > 0 else 0.0

    return DiscourseStats(
        total_markers=len(matches),
        unique_markers=len(by_marker),
        by_function={fn: by_function.get(fn, 0) for fn in DISCOURSE_MARKERS.keys()},
        by_marker=dict(by_marker),
        density_per_100_words=round(density, 3),
    )


def all_function_categories() -> list[str]:
    return list(DISCOURSE_MARKERS.keys())
