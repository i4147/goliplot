"""Language detection backends: CLD2 when available, pure Python otherwise."""

from .base import Detector, Error, Language, UnknownLanguage

__all__ = ["Detector", "Language", "Error", "UnknownLanguage"]
