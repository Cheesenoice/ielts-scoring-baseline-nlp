"""SpacyAnnotator: production-path NLP wrapper combining all sub-modules.

This is the **library-based** path. The from-scratch counterparts (HMM POS
tagger, arc-standard dependency parser, BPE tokenizer) live in Phase 3
notebooks under ``notebooks/03_*.ipynb`` and are the algorithmic defense for
the grader.

Output schema for ``annotate_essay``:

```python
{
    "id": "abc123...",
    "word_count": 287,
    "sentences": ["...", "..."],
    "num_sentences": 12,
    "tokens": [{text, lemma, pos, tag, dep, head_text}, ...],  # if include_tokens
    "pos_stats": {...},          # from pos.py
    "dep_stats": {...},          # from dependency.py
    "discourse_stats": {...},    # from discourse.py
    "grammar_stats": {...}       # from grammar.py (or empty stub if unavailable)
}
```
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Iterator, Optional

from . import dependency as dep_mod
from . import discourse as disc_mod
from . import grammar as gram_mod
from . import pos as pos_mod

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TokenAnnotation:
    text: str
    lemma: str
    pos: str
    tag: str
    dep: str
    head_text: str


class SpacyAnnotator:
    """Stable interface around spaCy + LanguageTool.

    The constructor lazy-imports spaCy so unit tests that only touch the pure
    helper modules (``pos``, ``dependency``, ``discourse``, ``grammar`` stubs)
    don't require ``en_core_web_sm``.
    """

    def __init__(
        self,
        model_name: str = "en_core_web_sm",
        enable_grammar: bool = True,
        disable: Optional[list[str]] = None,
    ) -> None:
        try:
            import spacy
        except ImportError as exc:
            raise RuntimeError(
                "spaCy not installed. Run `pip install -e '.[nlp]'`"
            ) from exc

        try:
            self.nlp = spacy.load(model_name, disable=disable or [])
        except OSError as exc:
            raise RuntimeError(
                f"spaCy model '{model_name}' not found. "
                "Run `python -m spacy download en_core_web_sm`."
            ) from exc

        self.grammar_checker = (
            gram_mod.get_default_checker() if enable_grammar else None
        )

    def annotate(self, text: str) -> list[TokenAnnotation]:
        """Token-level annotation only (legacy API)."""
        doc = self.nlp(text)
        return [
            TokenAnnotation(
                text=tok.text,
                lemma=tok.lemma_,
                pos=tok.pos_,
                tag=tok.tag_,
                dep=tok.dep_,
                head_text=tok.head.text,
            )
            for tok in doc
        ]

    def annotate_essay(
        self,
        essay: str,
        essay_id: str = "",
        include_tokens: bool = False,
    ) -> dict[str, Any]:
        doc = self.nlp(essay)
        return self._build_record(doc, essay, essay_id, include_tokens)

    def annotate_essays(
        self,
        essays: Iterable[tuple[str, str]],
        batch_size: int = 32,
        include_tokens: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Batched annotation. ``essays`` yields ``(essay_id, essay_text)`` tuples."""
        ids_and_texts = list(essays)
        ids = [eid for eid, _ in ids_and_texts]
        texts = [t for _, t in ids_and_texts]
        for eid, text, doc in zip(
            ids,
            texts,
            self.nlp.pipe(texts, batch_size=batch_size),
        ):
            yield self._build_record(doc, text, eid, include_tokens)

    def _build_record(
        self,
        doc: Any,
        essay: str,
        essay_id: str,
        include_tokens: bool,
    ) -> dict[str, Any]:
        sentences = [sent.text.strip() for sent in doc.sents]
        token_list = list(doc)

        pos_s = pos_mod.pos_stats(token_list)
        dep_s = dep_mod.dependency_stats(doc.sents)
        disc_s = disc_mod.discourse_stats(essay)
        gram_s = (
            self.grammar_checker.check(essay)
            if self.grammar_checker is not None
            else gram_mod.empty_stats()
        )

        record: dict[str, Any] = {
            "id": essay_id,
            "word_count": pos_s.total_alpha_tokens,
            "num_sentences": len(sentences),
            "sentences": sentences,
            "pos_stats": asdict(pos_s),
            "dep_stats": asdict(dep_s),
            "discourse_stats": asdict(disc_s),
            "grammar_stats": asdict(gram_s),
        }

        if include_tokens:
            record["tokens"] = [
                {
                    "text": tok.text,
                    "lemma": tok.lemma_,
                    "pos": tok.pos_,
                    "tag": tok.tag_,
                    "dep": tok.dep_,
                    "head_text": tok.head.text,
                }
                for tok in token_list
            ]
        return record
