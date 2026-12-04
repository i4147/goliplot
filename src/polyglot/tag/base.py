"""POS tagging and named-entity chunking.

The models are shallow neural networks over external word embeddings; the
math is kept byte-compatible with the 15.10 series so the original model
files keep working. Only the surrounding code is modernized (lru_cache
instead of a hand-rolled memoize, f-strings, type hints).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from functools import lru_cache

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["POSTagger", "NEChunker", "get_pos_tagger", "get_ner_tagger"]

NER_ID_TAG = {0: "O", 1: "I-PER", 2: "I-LOC", 3: "I-ORG"}

POS_TAG_ID = {
    "ADJ": 0,
    "ADP": 1,
    "ADV": 2,
    "AUX": 3,
    "CONJ": 4,
    "DET": 5,
    "INTJ": 6,
    "NOUN": 7,
    "NUM": 8,
    "PART": 9,
    "PRON": 10,
    "PROPN": 11,
    "PUNCT": 12,
    "SCONJ": 13,
    "SYM": 14,
    "VERB": 15,
    "X": 16,
}

POS_ID_TAG = {v: k for k, v in POS_TAG_ID.items()}

type Annotation = tuple[str, str]
"""PEP 695 type alias: (word, predicted tag) pairs."""


class TaggerBase:
    """Shared feature extraction for the shallow network taggers."""

    PAD = "<PAD>"
    START = "<S>"
    END = "</S>"
    UNK = "<UNK>"

    def __init__(self, lang: str = "en") -> None:
        self.lang = lang
        self.predictor = self._load_network()
        self.ID_TAG: dict[int, str] = {}
        self.add_bias = True
        self.context = 2

    @staticmethod
    def ngrams(sequence: list[str], n: int) -> Iterator[tuple[str, ...]]:
        """Yield ``2n + 1``-sized windows centered on each token."""
        seq = (n - 1) * [TaggerBase.PAD] + [TaggerBase.START] + sequence + [TaggerBase.END] + (n - 1) * [TaggerBase.PAD]
        for i in range(n, n + len(sequence)):
            yield tuple(seq[i - n : i + n + 1])

    def _load_network(self):
        raise NotImplementedError

    def annotate(self, sent: list[str]) -> list[Annotation]:
        """Return ``(word, tag)`` pairs for every word of the sentence."""
        words: list[str] = []
        preds: list[str] = []
        for word, fv in self.sent2examples(sent):
            probs = self.predictor(fv)
            tag = self.ID_TAG[int(np.argmax(probs))]
            words.append(word)
            preds.append(tag)
        return list(zip(words, preds, strict=True))

    def sent2examples(self, sent: list[str]) -> Iterator[Annotation]:
        embeddings = self.embeddings
        words = [w if w in embeddings else TaggerBase.UNK for w in sent]
        windows = TaggerBase.ngrams(words, self.context)
        for word, window in zip(sent, windows, strict=True):
            fv = np.concatenate([np.asarray(embeddings[w]).ravel() for w in window])
            if self.add_bias:
                fv = np.concatenate((fv, np.ones(1)))
            yield word, fv


class NEChunker(TaggerBase):
    """Named-entity chunker (PER/LOC/ORG) for one language."""

    def __init__(self, lang: str = "en") -> None:
        super().__init__(lang=lang)
        self.ID_TAG = NER_ID_TAG

    def _load_network(self):
        from ..load import load_embeddings, load_ner_model

        self.embeddings = load_embeddings(self.lang, type="cw")
        self.embeddings.normalize_words(inplace=True)
        self.model = load_ner_model(lang=self.lang, version=2)
        first_layer, second_layer = self.model

        def predict_proba(input_: np.ndarray) -> np.ndarray:
            hidden = np.tanh(np.dot(first_layer, input_))
            hidden = np.hstack((hidden, np.ones((hidden.shape[0], 1))))
            output = (second_layer * hidden).sum(axis=1)
            output_ = 1.0 / (1.0 + np.exp(-output))
            probs = output_ / output_.sum()
            return probs

        return predict_proba


class POSTagger(TaggerBase):
    """Universal POS tagger for one language."""

    def __init__(self, lang: str = "en") -> None:
        super().__init__(lang=lang)
        self.ID_TAG = POS_ID_TAG
        self.add_bias = False

    def _load_network(self):
        from ..load import load_embeddings, load_pos_model

        self.embeddings = load_embeddings(self.lang, type="cw")
        self.model = load_pos_model(lang=self.lang, version=2)

        def predict_proba(input_: np.ndarray) -> np.ndarray:
            hidden = np.tanh(np.dot(input_, self.model["W1"]) + self.model["b1"])
            output = np.dot(hidden, self.model["W2"]) + self.model["b2"]
            scores = np.exp(output)
            probs = scores / scores.sum()
            return probs

        return predict_proba


@lru_cache(maxsize=None)
def get_pos_tagger(lang: str = "en") -> POSTagger:
    return POSTagger(lang=lang)


@lru_cache(maxsize=None)
def get_ner_tagger(lang: str = "en") -> NEChunker:
    return NEChunker(lang=lang)
