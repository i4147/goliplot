"""Language detection with a pluggable backend.

Backends, in order of preference:

1. ``pycld2`` (install with ``pip install goliplot[cld2]``) — the original
   CLD2 detector, byte-for-byte compatible behavior.
2. A pure-Python statistical detector (:mod:`goliplot.detect.profiles`)
   built on Unicode-script analysis and stopword scoring — zero native
   dependencies, always available.

The public API is unchanged from the 15.10 series::

    >>> from goliplot.detect import Detector
    >>> Detector("Good morning!").language.code
    'en'
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ..utils import pretty_list
from . import profiles
from .langids import isoLangs

try:  # optional native backend
    import pycld2 as cld2
except ImportError:
    cld2 = None

logger = logging.getLogger(__name__)

__all__ = ["Detector", "Language", "Error", "UnknownLanguage"]


class Error(Exception):
    """Base class for detection errors."""


class UnknownLanguage(Error):
    """Raised when no backend can identify the language of the text."""


def _display_name(code: str) -> str | None:
    entry = isoLangs.get(code.split("-")[0].lower())
    if not entry:
        return None
    return entry["name"].split(";")[0].split(",")[0].strip()


@dataclass(frozen=True, slots=True)
class Language:
    """A detected language with its confidence and evidence size."""

    code: str
    confidence: float = 100.0
    read_bytes: int = 0
    display_name: str | None = None

    @property
    def name(self) -> str:
        """Human-readable English name, e.g. ``English``."""
        return self.display_name or _display_name(self.code) or self.code

    @classmethod
    def from_code(cls, code: str) -> Language:
        return cls(code=code, confidence=100.0, read_bytes=0)

    def __str__(self) -> str:
        return (
            f"name: {self.name:<12}code: {self.code:<9}"
            f"confidence: {self.confidence:>5.1f} read bytes:{self.read_bytes:>6}"
        )


class Detector:
    """Detect the languages used in a snippet of text."""

    def __init__(self, text: str, quiet: bool = False) -> None:
        self._text = text
        self.reliable = True
        """False if the detector used a best-effort strategy."""
        self.quiet = quiet
        """If true, exceptions will be silenced."""
        self.languages: list[Language] = []
        self.language: Language | None = None
        self.detect(text)

    @staticmethod
    def supported_languages() -> list[str]:
        if cld2 is not None:
            return [name.capitalize() for name, _code in cld2.LANGUAGES if not name.startswith("X_")]
        return profiles.supported_language_names()

    def detect(self, text: str) -> Language:
        if cld2 is not None:
            language = self._detect_cld2(text)
        else:
            language = self._detect_fallback(text)
        self.language = language
        return language

    def _detect_cld2(self, text: str) -> Language:
        encoded = text.encode("utf-8")
        reliable, _index, top_3 = cld2.detect(encoded, bestEffort=False)  # type: ignore[union-attr]
        if not reliable:
            self.reliable = False
            reliable, _index, top_3 = cld2.detect(encoded, bestEffort=True)  # type: ignore[union-attr]
            if not reliable and not self.quiet:
                raise UnknownLanguage("Try passing a longer snippet of text")
            logger.warning("Detector is not able to detect the language reliably.")
        self.languages = [Language(*choice) for choice in top_3]
        return self.languages[0]

    def _detect_fallback(self, text: str) -> Language:
        ranked = profiles.rank_languages(text)
        read_bytes = len(text.encode("utf-8"))
        reliable = bool(ranked) and profiles.is_reliable(text)
        if not ranked:
            # No signal at all: report an unknown language like cld2 would.
            self.languages = [Language(code="unknownlanguage", confidence=0.0, read_bytes=read_bytes)]
            self.reliable = False
            if not self.quiet:
                raise UnknownLanguage("Try passing a longer snippet of text")
            logger.warning("Detector is not able to detect the language reliably.")
            return self.languages[0]
        if not reliable:
            self.reliable = False
            logger.warning("Detector is not able to detect the language reliably.")
        self.languages = [
            Language(code=code, confidence=confidence, read_bytes=read_bytes) for code, confidence in ranked
        ]
        return self.languages[0]

    def __str__(self) -> str:
        header = f"Prediction is reliable: {self.reliable}\n"
        return header + "\n".join(f"Language {i + 1}: {lang}" for i, lang in enumerate(self.languages))

    def __repr__(self) -> str:
        return f"Detector(language={self.language!r}, reliable={self.reliable})"


__all__ += ["pretty_list"]
