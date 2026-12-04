"""Vocabulary expanders: map unseen surface forms to known vocabulary ids.

``CaseExpander`` recovers casing variants (lower/title/upper) and
``DigitExpander`` maps numbers to the ``#`` placeholder word, mirroring how
the original goliplot preprocessing treated its embeddings.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict

from .base import OrderedVocabulary

logger = logging.getLogger(__name__)

__all__ = ["VocabExpander", "CaseExpander", "DigitExpander"]


class VocabExpander(OrderedVocabulary):
    """A vocabulary that also answers for derived forms of its words."""

    def __init__(self, vocabulary: OrderedVocabulary, formatters, strategy: str) -> None:
        super().__init__(vocabulary.words)
        self.strategy = strategy
        self._vocab = vocabulary
        self.aux_word_id: dict[str, list[int] | tuple[int, ...] | int] = defaultdict(list)
        self.formatters = list(formatters)
        self.expand(self.formatters)
        self.aux_id_word = {id_: w for w, id_ in self.aux_word_id.items()}

    def __getitem__(self, key: str):
        try:
            return self._vocab[key]
        except KeyError:
            try:
                return self.aux_word_id[key]
            except KeyError:
                return self.approximate_ids(key)

    def __contains__(self, key: str) -> bool:
        return (key in self._vocab) or (key in self.aux_word_id) or bool(self.approximate(key))

    def __len__(self) -> int:
        return len(self._vocab) + len(self.aux_word_id)

    def __delitem__(self, key: str) -> None:
        raise NotImplementedError("It is quite complex, let us do it in the future")

    def format(self, w: str) -> list[str]:
        return [f(w) for f in self.formatters]

    def approximate(self, w: str) -> dict[str, int]:
        formatted = self.format(w)
        return {w_: self[w_] for w_ in formatted if (w_ in self._vocab) or (w_ in self.aux_word_id)}

    def approximate_ids(self, key: str):
        ids = list(self.approximate(key).values())
        if not ids:
            raise KeyError(f"{key} not found")
        if self.strategy == "most_frequent":
            return min(ids)
        return tuple(sorted(ids))

    def _expand(self, formatter) -> None:
        for w in self.word_id:
            w_ = formatter(w)
            if w_ not in self._vocab:
                self.aux_word_id[w_].append(self.word_id[w])

    def expand(self, formatters) -> None:
        for formatter in formatters:
            self._expand(formatter)
        if self.strategy == "average":
            self.aux_word_id = {w: tuple(sorted(ids)) for w, ids in self.aux_word_id.items()}
        elif self.strategy == "most_frequent":
            self.aux_word_id = {w: min(ids) for w, ids in self.aux_word_id.items()}
        else:
            raise ValueError("A strategy is needed")

        words_added = list(self.aux_word_id.keys())
        logger.info("We have %d original words.", len(self._vocab))
        logger.info("Added %d new words.", len(words_added))
        logger.info("The new total number of words is %d", len(self))
        logger.debug("Words added\n%s\n", " ".join(words_added))


class CaseExpander(VocabExpander):
    """Add lower/title/upper case variants of every vocabulary word."""

    def __init__(self, vocabulary: OrderedVocabulary, strategy: str = "most_frequent") -> None:
        formatters = [str.lower, str.title, str.upper]
        super().__init__(vocabulary=vocabulary, formatters=formatters, strategy=strategy)


class DigitExpander(VocabExpander):
    """Map every digit occurrence to ``#`` (e.g. ``1963`` → ``####``)."""

    def __init__(self, vocabulary: OrderedVocabulary, strategy: str = "most_frequent") -> None:
        pattern = re.compile("[0-9]")
        formatters = [lambda x: pattern.sub("#", x)]
        super().__init__(vocabulary=vocabulary, formatters=formatters, strategy=strategy)
