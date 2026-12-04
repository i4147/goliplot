"""Script transliteration based on letter-alignment probability tables."""

from __future__ import annotations

from math import log

from ..load import load_transliteration_table
from ..utils import PathLike

__all__ = ["Transliterator"]


class Transliterator:
    """Rewrite words of one script in the alphabet of another language.

    Note: the 15.10 series called ``self.decoder(word)`` on the *original*
    word (dropping the encoder's output) — chained transliteration between
    two non-English languages was broken. This edition correctly chains
    ``decoder(encoder(word))``.
    """

    def __init__(self, source_lang: str = "en", target_lang: str = "en") -> None:
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.decoder = self._decoder()
        """Transliterate a string towards the target language."""
        self.encoder = self._encoder()
        """Transliterate a string towards English."""

    def _decoder(self):
        if self.target_lang == "en":
            return Transliterator._dummy_coder
        weights = load_transliteration_table(self.target_lang)
        return Transliterator._transliterate_string(weights["decoder"])

    def _encoder(self):
        if self.source_lang == "en":
            return Transliterator._dummy_coder
        weights = load_transliteration_table(self.source_lang)
        return Transliterator._transliterate_string(weights["encoder"])

    @staticmethod
    def _dummy_coder(word: str) -> str:
        return word

    def transliterate(self, word: str) -> str:
        return self.decoder(self.encoder(word))

    @staticmethod
    def _transliterate_string(weight: dict[tuple[str, str], float], ngram1: int = 6, ngram2: int = 6):
        """Build a cost-minimizing transliteration function for one table."""

        def translate_string(word: str) -> str:
            unlimited = 99999.0
            word = word.lower().strip()
            best_source_string = [""] * (len(word) + 1)
            best_target_string = [""] * (len(word) + 1)
            best_string_cost = [unlimited] * (len(word) + 1)
            best_string_cost[0] = 0.0
            for i in range(1, len(word) + 1):
                for j in range(1, ngram1 + 1):
                    if i >= j:
                        piece = word[i - j : i]
                        for item in weight:
                            if item[0].strip() == piece:
                                cost = -log(weight[item])
                                if best_string_cost[i - j] < unlimited:
                                    candidate = best_string_cost[i - j] + cost
                                    if candidate < best_string_cost[i]:
                                        best_source_string[i] = best_source_string[i - j] + piece
                                        best_target_string[i] = best_target_string[i - j] + item[1].strip()
                                        best_string_cost[i] = candidate
            return best_target_string[len(word)]

        return translate_string
