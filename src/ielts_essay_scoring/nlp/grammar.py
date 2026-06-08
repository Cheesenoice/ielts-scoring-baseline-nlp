"""LanguageTool grammar-error wrapper with graceful degradation.

LanguageTool (LT) is a Java-based open-source grammar/style checker (>2k rules).
We use it for **error counting and categorization** only; we don't apply its
corrections. This is consistent with the engineering rule in AGENTS.md:
"Do not auto-correct grammar/spelling in preprocessing."

If Java or the ``language-tool-python`` package isn't available, this module
returns a stub result with ``available=False`` plus a one-time warning, so the
overall annotation pipeline still completes.

LanguageTool categories we aggregate (LT's own taxonomy):
- ``GRAMMAR``     : subject-verb agreement, tense, articles
- ``TYPOS``       : spelling
- ``PUNCTUATION`` : commas, semicolons, etc.
- ``TYPOGRAPHY``  : capitalization, spacing
- ``COLLOCATIONS``: word combination errors
- ``STYLE``       : redundancy, wordiness
- ``CASING``      : capitalization
- ``MISC``        : anything else

We deliberately do NOT filter the matches by severity; learner essays are noisy
and we want raw counts that classical features (Phase 4) can use directly.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger(__name__)

CATEGORIES = (
    "GRAMMAR",
    "TYPOS",
    "PUNCTUATION",
    "TYPOGRAPHY",
    "COLLOCATIONS",
    "STYLE",
    "CASING",
    "MISC",
)


@dataclass(frozen=True)
class GrammarStats:
    available: bool
    total_errors: int
    error_rate_per_100_words: float
    by_category: dict[str, int]


class LanguageToolChecker:
    """Thin wrapper around ``language_tool_python.LanguageTool``.

    Construction is lazy and tolerant: if the dependency or Java is missing,
    ``self.tool`` stays ``None`` and ``check()`` returns an empty stub.
    """

    def __init__(self, language: str = "en-US") -> None:
        self.tool = None
        self.warning_emitted = False
        try:
            import language_tool_python  # type: ignore[import-not-found]
        except ImportError:
            log.warning(
                "language_tool_python not installed. Grammar features will be "
                "unavailable. Install via `pip install -e '.[nlp]'`."
            )
            return

        try:
            self.tool = language_tool_python.LanguageTool(language)
        except Exception as exc:  # broad: Java missing, network issues, etc.
            log.warning(
                "Failed to start LanguageTool (Java may be missing): %s. "
                "Grammar features will be unavailable.",
                exc,
            )

    def is_available(self) -> bool:
        return self.tool is not None

    def check(self, text: str) -> GrammarStats:
        if self.tool is None:
            return GrammarStats(
                available=False,
                total_errors=0,
                error_rate_per_100_words=0.0,
                by_category={c: 0 for c in CATEGORIES},
            )

        matches = self.tool.check(text)
        counter: Counter[str] = Counter()
        for m in matches:
            cat = getattr(m, "category", "MISC") or "MISC"
            cat = cat.upper().split(":")[0].strip() or "MISC"
            if cat not in CATEGORIES:
                cat = "MISC"
            counter[cat] += 1

        word_count = max(len(text.split()), 1)
        rate = round(len(matches) / word_count * 100.0, 3)

        return GrammarStats(
            available=True,
            total_errors=len(matches),
            error_rate_per_100_words=rate,
            by_category={c: counter.get(c, 0) for c in CATEGORIES},
        )

    def close(self) -> None:
        if self.tool is not None:
            try:
                self.tool.close()
            except Exception:
                pass
            self.tool = None


def empty_stats() -> GrammarStats:
    return GrammarStats(
        available=False,
        total_errors=0,
        error_rate_per_100_words=0.0,
        by_category={c: 0 for c in CATEGORIES},
    )


_singleton: Optional[LanguageToolChecker] = None


def get_default_checker() -> LanguageToolChecker:
    """Return a process-wide checker (LT startup is expensive ~2s)."""
    global _singleton
    if _singleton is None:
        _singleton = LanguageToolChecker()
    return _singleton
