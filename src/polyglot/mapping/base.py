"""Vocabulary containers: plain, ordered and counted."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
from typing import Any

from ..base import TextFile
from ..utils import PathLike, _open

type WordCount = dict[str, int]
"""PEP 695 type alias: word → occurrence count."""

__all__ = ["VocabularyBase", "OrderedVocabulary", "CountedVocabulary"]


def count(lines: Iterable[str]) -> Counter[str]:
    """Count word frequencies in a chunk of lines (pool-friendly worker)."""
    words = [word for line in lines for word in line.split()]
    return Counter(words)


class VocabularyBase:
    """Map words to dense ids, sorted alphabetically."""

    def __init__(self, words: Iterable[str] | None = None) -> None:
        cleaned = self.sanitize_words(words or ())
        self.word_id: dict[str, int] = {w: i for i, w in enumerate(sorted(cleaned))}
        self.id_word: dict[int, str] = {i: w for w, i in self.word_id.items()}

    @staticmethod
    def sanitize_words(words: Iterable[str]) -> Iterator[str]:
        for word in words:
            if isinstance(word, bytes):
                word = word.decode("utf-8")
            yield word

    def __iter__(self) -> Iterator[str]:
        # Iterate word_id (not id_word) so deletions are visible mid-iteration.
        yield from (w for w, _i in sorted(self.word_id.items(), key=lambda wc: wc[1]))

    @property
    def words(self) -> list[str]:
        return list(self)

    def __str__(self) -> str:
        return "\n".join(self.words)

    def __getitem__(self, key: str) -> int:
        if isinstance(key, bytes):
            key = key.decode("utf-8")
        return self.word_id[key]

    def __contains__(self, key: str) -> bool:
        return key in self.word_id

    def __delitem__(self, key: str) -> None:
        del self.word_id[key]
        self.id_word = dict(enumerate(self.words))
        self.word_id = {w: i for i, w in self.id_word.items()}

    def __len__(self) -> int:
        return len(self.word_id)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def getstate(self) -> list[str]:
        return list(self.words)

    @classmethod
    def from_vocabfile(cls, filename: PathLike) -> VocabularyBase:
        words = [x.strip() for x in _open(filename, "r").read().splitlines()]
        return cls(words=words)


class OrderedVocabulary(VocabularyBase):
    """A vocabulary whose ids follow the caller-supplied word order."""

    def __init__(self, words: Iterable[str] | None = None) -> None:
        cleaned = list(self.sanitize_words(words or ()))
        self.word_id = {w: i for i, w in enumerate(cleaned)}
        self.id_word = {i: w for w, i in self.word_id.items()}

    def most_frequent(self, k: int) -> OrderedVocabulary:
        return OrderedVocabulary(words=self.words[:k])


class CountedVocabulary(OrderedVocabulary):
    """A vocabulary ordered by frequency, remembering each word's count."""

    def __init__(self, word_count: Mapping[str, int] | Iterable[tuple[str, int]] | None = None) -> None:
        if word_count is None:
            items: list[tuple[str, int]] = []
        elif isinstance(word_count, Mapping):
            items = list(word_count.items())
        else:
            items = list(word_count)
        sorted_counts = sorted(items, key=lambda wc: wc[1], reverse=True)
        super().__init__(words=[w for w, _c in sorted_counts])
        self.word_count: WordCount = dict(sorted_counts)

    @staticmethod
    def from_textfiles(files: Any, workers: int = 1, job_size: int = 1000) -> CountedVocabulary:
        total: Counter[str] = Counter()
        if workers == 1:
            for lines in files.iter_chunks(job_size):
                total.update(count(lines))
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                for counted in executor.map(CountedVocabulary.from_textfile, files.names):
                    total.update(Counter(counted.word_count))
        return CountedVocabulary(word_count=total)

    @classmethod
    def from_textfile(cls, textfile: TextFile | str, workers: int = 1, job_size: int = 1000) -> CountedVocabulary:
        total: Counter[str] = Counter()
        if isinstance(textfile, (str, StringIO)):
            textfile = TextFile(textfile)
        for result in textfile.apply(count, workers, job_size):
            total.update(result)
        return CountedVocabulary(word_count=total)

    def most_frequent(self, k: int) -> CountedVocabulary:
        word_count = {w: self.word_count[w] for w in self.words[:k]}
        return CountedVocabulary(word_count=word_count)

    def min_count(self, n: int = 1) -> CountedVocabulary:
        word_count = {w: c for w, c in self.word_count.items() if c >= n}
        return CountedVocabulary(word_count=word_count)

    def __str__(self) -> str:
        return "\n".join(f"{w}\t{self.word_count[w]}" for w in self.words)

    def __delitem__(self, key: str) -> None:
        super().__delitem__(key)
        self.word_count = {w: self.word_count[w] for w in self}

    def getstate(self) -> tuple[list[str], list[int]]:
        words = list(self.words)
        counts = [self.word_count[w] for w in words]
        return (words, counts)

    @classmethod
    def from_vocabfile(cls, filename: PathLike) -> CountedVocabulary:
        pairs = [x.strip().split() for x in _open(filename, "r").read().splitlines()]
        word_count = {w: int(c) for w, c in pairs}
        return cls(word_count=word_count)
