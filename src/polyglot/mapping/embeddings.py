"""Word embeddings backed by numpy arrays.

Modernization notes versus the 15.10 series:

* ``np.fromstring`` (removed in numpy 2.0) replaced by ``np.frombuffer``.
* Word normalization guards against zero-norm rows (previously produced
  ``nan`` silently).
* Loading legacy Python 2 pickles still works via the ``latin1`` fallback.
* gensim import helpers were dropped (gensim's API changed upstream); use
  :meth:`Embedding.from_word2vec` instead.
"""

from __future__ import annotations

import logging
import pickle
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from numpy import float32

from ..utils import PathLike, _open
from .base import CountedVocabulary, OrderedVocabulary

logger = logging.getLogger(__name__)

__all__ = ["Embedding"]


class Embedding:
    """A word embedding table: a vocabulary plus aligned numpy vectors."""

    def __init__(self, vocabulary: OrderedVocabulary, vectors: np.ndarray) -> None:
        self.vocabulary = vocabulary
        self.vectors = np.asarray(vectors)
        if len(self.vocabulary) != self.vectors.shape[0]:
            raise ValueError(f"Vocabulary has {len(self.vocabulary)} items but we have {self.vectors.shape[0]} vectors")

    def __getitem__(self, k: str) -> np.ndarray:
        return self.vectors[self.vocabulary[k]]

    def __contains__(self, k: str) -> bool:
        return k in self.vocabulary

    def __delitem__(self, k: str) -> None:
        index = self.vocabulary[k]
        del self.vocabulary[k]
        self.vectors = np.delete(self.vectors, index, 0)

    def __len__(self) -> int:
        return len(self.vocabulary)

    def __iter__(self) -> Iterator[tuple[str, np.ndarray]]:
        for w in self.vocabulary:
            yield w, self[w]

    @property
    def words(self) -> list[str]:
        return self.vocabulary.words

    @property
    def shape(self) -> tuple[int, ...]:
        return self.vectors.shape

    def apply_expansion(self, expansion: type) -> None:
        """Replace the vocabulary with an expanded copy (see ``expansion``)."""
        self.vocabulary = expansion(self.vocabulary)

    def get(self, k: str, default=None):
        try:
            return self[k]
        except KeyError:
            return default

    def most_frequent(self, k: int, inplace: bool = False) -> Embedding:
        vocabulary = self.vocabulary.most_frequent(k)
        vectors = np.asarray([self[w] for w in vocabulary])
        if inplace:
            self.vocabulary = vocabulary
            self.vectors = vectors
            return self
        return Embedding(vectors=vectors, vocabulary=vocabulary)

    def normalize_words(self, ord: int | None = 2, inplace: bool = False) -> Embedding:  # noqa: A002
        """L2-normalize every word vector (``ord=None`` also means L2)."""
        if ord == 2:
            ord = None
        norms = np.linalg.norm(self.vectors, ord, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0  # zero vectors stay zero instead of nan
        vectors = self.vectors / norms
        if inplace:
            self.vectors = vectors
            return self
        return Embedding(vectors=vectors, vocabulary=self.vocabulary)

    def nearest_neighbors(self, word: str, top_k: int = 10) -> list[str]:
        point = self[word]
        diff = self.vectors - point
        distances = np.linalg.norm(diff, axis=1)
        top_ids = distances.argsort()[1 : top_k + 1]
        return [self.vocabulary.id_word[int(i)] for i in top_ids]

    def distances(self, word: str, words: list[str]) -> np.ndarray:
        point = self[word]
        vectors = np.asarray([self[w] for w in words])
        diff = vectors - point
        return np.linalg.norm(diff, axis=1)

    @staticmethod
    def from_word2vec_vocab(fvocab: PathLike) -> CountedVocabulary:
        counts: dict[str, int] = {}
        with _open(fvocab) as fin:
            for line in fin:
                word, frequency = str(line).strip().split()
                counts[word] = int(frequency)
        return CountedVocabulary(word_count=counts)

    @staticmethod
    def _from_word2vec_binary(fname: PathLike) -> tuple[list[str], np.ndarray]:
        with _open(fname, "rb") as fin:
            words: list[str] = []
            header = fin.readline().decode("utf-8")
            vocab_size, layer1_size = map(int, header.split())
            vectors = np.zeros((vocab_size, layer1_size), dtype=float32)
            binary_len = np.dtype(float32).itemsize * layer1_size
            for line_no in range(vocab_size):
                chars = []
                while True:
                    ch = fin.read(1)
                    if ch == b" ":
                        break
                    if ch != b"\n":
                        chars.append(ch)
                words.append(b"".join(chars).decode("utf-8", errors="replace"))
                vectors[line_no, :] = np.frombuffer(fin.read(binary_len), dtype=float32)
            return words, vectors

    @staticmethod
    def _from_word2vec_text(fname: PathLike) -> tuple[list[str], np.ndarray]:
        with _open(fname, "rb") as fin:
            words: list[str] = []
            vectors: list[list[float]] = []
            header = fin.readline().decode("utf-8")
            vocab_size, layer1_size = map(int, header.split())
            for line_no, line in enumerate(fin):
                parts = line.decode("utf-8", errors="replace").strip().split()
                if len(parts) == layer1_size + 1:
                    word, weights = parts[0], list(map(float32, parts[1:]))
                elif len(parts) == layer1_size + 2:
                    word = " ".join(parts[:2])
                    weights = list(map(float32, parts[2:]))
                else:
                    logger.warning(
                        "We ignored line number %d because of unrecognized number of columns",
                        line_no,
                    )
                    continue
                words.append(word)
                vectors.append(weights)
            return words, np.asarray(vectors, dtype=np.float32)

    @staticmethod
    def from_word2vec(fname: PathLike, fvocab: PathLike | None = None, binary: bool = False) -> Embedding:
        vocabulary: OrderedVocabulary | CountedVocabulary | None = None
        if fvocab is not None:
            logger.info("loading word counts from %s", fvocab)
            vocabulary = Embedding.from_word2vec_vocab(fvocab)
        logger.info("loading projection weights from %s", fname)
        if binary:
            words, vectors = Embedding._from_word2vec_binary(fname)
        else:
            words, vectors = Embedding._from_word2vec_text(fname)
        if vocabulary is None:
            vocabulary = OrderedVocabulary(words=words)
        return Embedding(vocabulary=vocabulary, vectors=vectors)

    @staticmethod
    def load(fname: PathLike) -> Embedding:
        """Load a pickled embedding saved by :meth:`save` (legacy files too)."""
        content = Path(fname).read_bytes() if Path(fname).suffix in {"", ".pkl"} else _open(fname).read()
        if isinstance(content, bytes):
            state = pickle.loads(content, encoding="latin1")
        else:
            state = pickle.loads(content, encoding="latin1")
        voc, vec = state
        if len(voc) == 2:
            words, counts = voc
            word_count = dict(zip(words, counts, strict=True))
            vocab: OrderedVocabulary = CountedVocabulary(word_count=word_count)
        else:
            vocab = OrderedVocabulary(voc)
        return Embedding(vocabulary=vocab, vectors=vec)

    def save(self, fname: PathLike) -> None:
        vec = self.vectors
        voc = self.vocabulary.getstate()
        state = (voc, vec)
        with open(fname, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
