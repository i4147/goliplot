"""Word and sentence tokenization.

The 15.10 series required PyICU for all tokenization. This edition keeps ICU
as the highest-quality backend (``pip install goliplot[icu]``) and adds a
pure-Python regex fallback with the same ``transform``/``Sequence`` API, so
the package works out of the box everywhere.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from goliplot.base import Sequence

try:  # optional native backend
    from icu import BreakIterator, Locale as IcuLocale
except ImportError:
    BreakIterator = None  # type: ignore[assignment,misc]
    IcuLocale = None  # type: ignore[assignment,misc]

__all__ = ["SentenceTokenizer", "WordTokenizer"]

# words (with intra-word apostrophes/hyphens), standalone punctuation, or a
# whitespace run — together these partition any text.
_WORD_TOKEN_RE = re.compile(r"\w+(?:['’\-]\w+)*|[^\w\s]|\s+", re.UNICODE)

# sentence-final punctuation plus optional closing quotes/brackets
_SENT_CANDIDATE_RE = re.compile(r"([.!?…。？！])([\"'»”’\)\]]*)")

_ABBREVIATIONS = frozenset(
    "mr mrs ms dr prof sr jr st mt vs etc e.g i.e fig no vol chap sec al "
    "inc ltd co dept univ approx apt est jan feb mar apr may jun jul aug sep oct nov dec".split()
)


class Breaker(ABC):
    """Common machinery for ICU-backed and fallback segmentation."""

    #: PyICU factory method name used by concrete subclasses.
    _icu_factory: str | None = None

    def __init__(self, locale: str = "en") -> None:
        # Fix: the original passed the literal string "locale" to Locale().
        self.locale = locale
        if BreakIterator is not None and self._icu_factory is not None:
            self.breaker = getattr(BreakIterator, self._icu_factory)(IcuLocale(locale))
        else:
            self.breaker = None

    @abstractmethod
    def _fallback_boundaries(self, text: str) -> list[int]:
        """Return segmentation offsets for ``text`` (0 excluded, end included)."""

    def transform(self, sequence: Sequence) -> Sequence:
        """Segment every part of ``sequence``; returns a new Sequence.

        The returned sequence indexes *boundary offsets*, matching ICU
        semantics: each offset marks where a new segment starts, the last
        offset is the end of the text.
        """
        seq = Sequence(sequence.text)
        seq.idx = [0]
        for segment in sequence:
            offset = seq.idx[-1]
            if self.breaker is not None:
                self.breaker.setText(segment)
                boundaries = list(self.breaker)
            else:
                boundaries = self._fallback_boundaries(segment)
            seq.idx.extend(offset + b for b in boundaries)
        return seq

    def tokenize(self, text: str) -> list[str]:
        """Convenience wrapper: segment ``text`` and return its tokens."""
        return self.transform(Sequence(text)).tokens()


class SentenceTokenizer(Breaker):
    """Splits text into sentences (ICU rules, or a regex fallback)."""

    _icu_factory = "createSentenceInstance" if BreakIterator is not None else None

    def _fallback_boundaries(self, text: str) -> list[int]:
        cuts: list[int] = []
        for match in _SENT_CANDIDATE_RE.finditer(text):
            punct, closing = match.group(1), match.group(2)
            pos = match.end()
            rest = text[pos:]
            if punct == ".":
                # "...": let the final dot carry the boundary.
                if pos < len(text) and text[pos] == ".":
                    continue
                # Decimal numbers such as 3.5
                before = text[match.start(1) - 1 : match.start(1)]
                if before.isdigit() and rest[:1].isdigit():
                    continue
                previous_word = text[: match.start(1)].rsplit(maxsplit=1)[-1]
                previous_word = previous_word.strip("\"'»”’)]").lower()
                stem = previous_word.rstrip(".")
                if stem and (stem in _ABBREVIATIONS or previous_word in _ABBREVIATIONS):
                    continue
                if len(stem) == 1 and stem.isupper():
                    continue  # initials: "J. K. Rowling"
            # A lowercase letter right after ".|…" rarely starts a sentence
            # (URLs such as "example.com", "e.g.", unit separators, ...).
            if punct in ".…" and rest[:1].isalpha() and rest[:1].islower():
                continue
            cuts.append(pos)
        cuts.append(len(text))
        return cuts


class WordTokenizer(Breaker):
    """Splits text into words (ICU rules, or a regex fallback)."""

    _icu_factory = "createWordInstance" if BreakIterator is not None else None

    def _fallback_boundaries(self, text: str) -> list[int]:
        ends = [match.end() for match in _WORD_TOKEN_RE.finditer(text)]
        # Drop duplicate offsets (possible for zero-width matches) and keep
        # the final text end so sentence boundaries stay aligned.
        deduped = [end for i, end in enumerate(ends) if i == 0 or end != ends[i - 1]]
        return deduped
