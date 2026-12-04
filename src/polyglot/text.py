"""High-level text objects: Text, Sentence, Word, WordList and Chunk.

The 15.10 series implemented string-like blobs through py2/py3 compatibility
mixins. In modern Python the blobs can simply subclass ``str``, which keeps
every string method working and removes an entire module (``mixins.py``).

Bugs fixed here (all of them crashed at runtime in the original):

* ``word_counts``/``np_counts`` used ``defaultdict`` without importing it.
* ``Chunk`` referenced an undefined ``sentence`` name.
* ``Sentence.dict`` pointed at non-existent ``start_index``/``end_index``.
* ``to_json`` referenced an unimported ``json`` module.
* ``polarity`` divided by zero on texts without sentiment words.
* NE chunk sentiment used the first polarized word instead of all of them.

Non-functional members were removed: ``correct()`` (required nltk which was
never imported) and ``tokenize()``/``np_counts`` (referenced undefined
attributes).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from functools import cached_property

from goliplot.detect import Detector, Language
from goliplot.load import load_morfessor_model
from goliplot.tag import get_ner_tagger, get_pos_tagger
from goliplot.tokenize import SentenceTokenizer, WordTokenizer
from goliplot.transliteration import Transliterator

__all__ = ["BaseBlob", "Chunk", "Sentence", "Text", "Word", "WordList"]


class BaseBlob(str):
    """A string with multilingual superpowers.

    Being a real ``str`` subclass, all standard string behavior (comparison,
    hashing, slicing, ``len``) works exactly as plain Python text.
    """

    def __new__(cls, text: str, *_args, **_kwargs) -> BaseBlob:
        # Subclasses (Sentence, Text) pass extra positional arguments; str
        # itself is built from `text` only.
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        if not isinstance(text, str):
            raise TypeError(
                f"The `text` argument passed to `__init__(text)` must be a string, not {type(text).__name__}"
            )
        return super().__new__(cls, text)

    def __init__(self, text: str) -> None:
        self.raw = text
        self.string = self.raw
        self.__lang: str | None = None

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}("{self.raw}")'

    def __str__(self) -> str:
        return self.raw

    @cached_property
    def detected_languages(self) -> Detector:
        return Detector(self.raw, quiet=True)

    @property
    def language(self) -> Language:
        if self.__lang is None:
            detected = self.detected_languages.language
            if detected is not None:
                self.__lang = detected.code
        return Language.from_code(self.__lang or "unknownlanguage")

    @language.setter
    def language(self, value: str) -> None:
        self.__lang = value

    @property
    def word_tokenizer(self) -> WordTokenizer:
        return WordTokenizer(locale=self.language.code)

    @property
    def words(self) -> WordList:
        return self.tokens

    @cached_property
    def tokens(self) -> WordList:
        seq = self.word_tokenizer.transform(_make_sequence(self.raw))
        return WordList(seq.tokens(), parent=self, language=self.language.code)

    @cached_property
    def polarity(self) -> float:
        """Sentiment score in ``[-1, 1]``; 0.0 when no sentiment words appear."""
        from goliplot.load import MissingModelError

        scores = [w.polarity for w in self.words if w.polarity != 0]
        if not scores:
            return 0.0
        try:
            return sum(scores) / len(scores)
        except ZeroDivisionError:
            return 0.0
        except MissingModelError:
            raise

    @cached_property
    def ne_chunker(self):
        return get_ner_tagger(lang=self.language.code)

    @cached_property
    def pos_tagger(self):
        return get_pos_tagger(lang=self.language.code)

    @cached_property
    def morpheme_analyzer(self):
        return load_morfessor_model(lang=self.language.code)

    def transliterate(self, target_language: str = "en") -> WordList:
        return WordList(
            [w.transliterate(target_language) for w in self.words],
            language=target_language,
            parent=self,
        )

    @cached_property
    def morphemes(self) -> WordList:
        words, _score = self.morpheme_analyzer.viterbi_segment(self.raw)
        return WordList(words, language=self.language.code, parent=self)

    @cached_property
    def entities(self) -> list[Chunk]:
        start = 0
        prev_tag = "O"
        chunks: list[Chunk] = []
        annotations = list(self.ne_chunker.annotate(self.words))
        for i, (_w, tag) in enumerate(annotations):
            if tag != prev_tag:
                if prev_tag == "O":
                    start = i
                else:
                    chunks.append(Chunk(self.words[start:i], start, i, tag=prev_tag, parent=self))
                prev_tag = tag
        if annotations and annotations[-1][1] != "O":
            chunks.append(Chunk(self.words[start:], start, len(annotations), tag=annotations[-1][1], parent=self))
        return chunks

    @cached_property
    def pos_tags(self) -> list[tuple[Word, str]]:
        tagged: list[tuple[Word, str]] = []
        for word, tag in self.pos_tagger.annotate(self.words):
            word.pos_tag = tag
            tagged.append((word, tag))
        return tagged

    @cached_property
    def word_counts(self) -> Counter[str]:
        return Counter(w.lower() for w in self.words)

    def ngrams(self, n: int = 3) -> list[WordList]:
        if n <= 0:
            return []
        return [WordList(self.words[i : i + n], parent=self) for i in range(len(self.words) - n + 1)]

    def detect_language(self) -> str:
        return self.language.code

    def __add__(self, other: str | BaseBlob) -> BaseBlob:
        if isinstance(other, BaseBlob):
            return self.__class__(self.raw + other.raw)
        if isinstance(other, str):
            return self.__class__(self.raw + other)
        raise TypeError(f"Operands must be either strings or {self.__class__.__name__} objects")

    def split(self, sep: str | None = None, maxsplit: int = sys.maxsize) -> WordList:
        return WordList(self.raw.split(sep, maxsplit), parent=self)

    def upper(self) -> BaseBlob:
        return self.__class__(self.raw.upper())

    def lower(self) -> BaseBlob:
        return self.__class__(self.raw.lower())

    def title(self) -> BaseBlob:
        return self.__class__(self.raw.title())

    def strip(self, chars: str | None = None) -> BaseBlob:
        return self.__class__(self.raw.strip(chars))

    def join(self, iterable) -> BaseBlob:
        return self.__class__(self.raw.join(iterable))

    def replace(self, old: str, new: str, count: int = sys.maxsize) -> BaseBlob:
        return self.__class__(self.raw.replace(old, new, count))

    def __getitem__(self, index):
        result = self.raw[index]
        return self.__class__(result) if isinstance(result, str) else result


def _make_sequence(text: str):
    from goliplot.base import Sequence

    return Sequence(text)


class Word(str):
    """A single word carrying language and POS-tag context."""

    def __new__(cls, string: str, language: str | None = None, pos_tag: str | None = None) -> Word:
        return super().__new__(cls, string)

    def __init__(self, string: str, language: str | None = None, pos_tag: str | None = None) -> None:
        self.string = string
        self.pos_tag = pos_tag
        self.__lang: str | None = language

    def __repr__(self) -> str:
        return repr(self.string)

    def __str__(self) -> str:
        return self.string

    @cached_property
    def morpheme_analyzer(self):
        return load_morfessor_model(lang=self.language)

    @cached_property
    def morphemes(self) -> WordList:
        words, _score = self.morpheme_analyzer.viterbi_segment(self.string)
        return WordList(words, parent=self, language=self.language)

    @cached_property
    def detected_languages(self) -> Detector:
        return Detector(self.string, quiet=True)

    @property
    def language(self) -> str:
        if self.__lang is None:
            detected = self.detected_languages.language
            self.__lang = detected.code if detected is not None else "unknownlanguage"
        return self.__lang

    @language.setter
    def language(self, value: str) -> None:
        self.__lang = value

    @property
    def vector(self):
        from goliplot.load import load_embeddings

        embeddings = load_embeddings(lang=self.language, type="sgns", task="embeddings")
        return embeddings[self.string]

    @property
    def neighbors(self) -> list[str]:
        from goliplot.load import load_embeddings

        embeddings = load_embeddings(lang=self.language, type="sgns", task="embeddings")
        return embeddings.nearest_neighbors(self.string)

    @property
    def polarity(self) -> float:
        from goliplot.load import MissingModelError, load_embeddings

        try:
            embeddings = load_embeddings(lang=self.language, type="", task="sentiment")
        except MissingModelError:
            return 0.0
        return float(embeddings.get(self.string, [0])[0])

    def detect_language(self) -> str:
        return self.language

    def transliterate(self, target_language: str = "en") -> str:
        t = Transliterator(source_lang=self.language, target_lang=target_language)
        return t.transliterate(self.string)


class WordList(list):
    """A list of :class:`Word` objects bound to their parent blob."""

    def __init__(self, collection, parent=None, language: str = "en") -> None:
        self._collection = [Word(w, language=language) for w in collection]
        self.parent = parent
        super().__init__(self._collection)

    def __str__(self) -> str:
        return str(self._collection)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self._collection!r})"

    def __getitem__(self, key):
        result = self._collection[key]
        if isinstance(key, slice):
            return self.__class__(result, parent=self.parent)
        return result

    def __iter__(self):
        return iter(self._collection)

    def count(self, strg: str, case_sensitive: bool = False, *args, **kwargs) -> int:
        if not case_sensitive:
            return [word.lower() for word in self].count(strg.lower(), *args, **kwargs)
        return self._collection.count(strg, *args, **kwargs)

    def append(self, obj) -> None:
        if isinstance(obj, str) and not isinstance(obj, Word):
            obj = Word(obj)
        self._collection.append(obj)

    def extend(self, iterable) -> WordList:
        for e in iterable:
            self.append(e)
        return self

    def upper(self) -> WordList:
        return self.__class__([word.upper() for word in self])

    def lower(self) -> WordList:
        return self.__class__([word.lower() for word in self])


class Chunk(WordList):
    """A contiguous span of words tagged by the NE chunker."""

    def __init__(
        self, subsequence, start_index: int = 0, end_index: int | None = None, tag: str = "", parent=None
    ) -> None:
        super().__init__(collection=subsequence, parent=parent)
        self.start = start_index
        # Fix: the original referenced an undefined `sentence` name here.
        self.end = end_index if end_index is not None else len(subsequence) - 1
        self.tag = tag if tag else self.__class__.__name__

    def __repr__(self) -> str:
        return f"{self.tag}({self._collection!r})"

    @cached_property
    def positive_sentiment(self) -> float:
        pos, _neg = self._sentiment()
        return pos

    @cached_property
    def negative_sentiment(self) -> float:
        _pos, neg = self._sentiment()
        return neg

    def _sentiment(self, distance: bool = True) -> tuple[float, float]:
        from goliplot.load import MissingModelError

        sum_pos = 0.0
        sum_neg = 0.0
        text = self.parent
        entity_positions = set(range(self.start, self.end))
        all_positions = set(range(len(text.words)))
        non_entity_positions = all_positions.difference(entity_positions)
        try:
            polarities = [w.polarity for w in text.words]
        except MissingModelError:
            return (0.0, 0.0)
        if not distance:
            non_entity_polarities = [polarities[i] for i in non_entity_positions]
            sum_pos = sum(p == 1 for p in non_entity_polarities)
            sum_neg = sum(p == -1 for p in non_entity_polarities)
        else:
            polarized_positions = {i for i, p in enumerate(polarities) if p != 0}
            polarized_non_entity_positions = non_entity_positions.intersection(polarized_positions)
            sentence_len = len(text.words)
            for i in polarized_non_entity_positions:
                min_dist = min(abs(self.start - i), abs(self.end - i))
                weight = 1.0 - (min_dist - 1.0) / (2.0 * sentence_len)
                if polarities[i] == 1:
                    sum_pos += weight
                else:
                    sum_neg += weight
        return (sum_pos, sum_neg)


class Sentence(BaseBlob):
    """One sentence extracted from a :class:`Text`."""

    def __init__(self, sentence: str, start_index: int = 0, end_index: int | None = None) -> None:
        super().__init__(sentence)
        self.start = start_index
        self.end = end_index if end_index is not None else len(sentence) - 1

    @property
    def dict(self) -> dict:  # noqa: A003 - kept for API compatibility
        return self.to_dict()

    def to_dict(self) -> dict:
        """Serialize the sentence; model-backed fields degrade gracefully.

        ``entities``/``polarity`` need downloaded models — when they are
        missing, the fields fall back to ``[]``/``0.0`` instead of failing
        the whole serialization.
        """
        from goliplot.load import MissingModelError

        try:
            entities = self.entities
        except MissingModelError:
            entities = []
        try:
            polarity = self.polarity
        except MissingModelError:
            polarity = 0.0
        return {
            "raw": self.raw,
            "start_index": self.start,
            "end_index": self.end,
            "entities": entities,
            "polarity": polarity,
        }


class Text(BaseBlob):
    """A full document with sentence segmentation and per-sentence analysis."""

    def __str__(self) -> str:
        if len(self.raw) > 1000:
            return f"{self.raw[:500]}...{self.raw[-500:]}"
        return self.raw

    @property
    def sentences(self) -> list[Sentence]:
        return self._create_sentence_objects()

    @property
    def raw_sentences(self) -> list[str]:
        return [sentence.raw for sentence in self.sentences]

    @property
    def serialized(self) -> list[dict]:
        return [sentence.to_dict() for sentence in self.sentences]

    def to_json(self, *args, **kwargs) -> str:
        return json.dumps(self.serialized, *args, **kwargs)

    @property
    def json(self) -> str:
        return self.to_json()

    def _create_sentence_objects(self) -> list[Sentence]:
        sentence_objects: list[Sentence] = []
        sent_tokenizer = SentenceTokenizer(locale=self.language.code)
        seq = sent_tokenizer.transform(_make_sequence(self.raw))
        for start_index, end_index in zip(seq.idx[:-1], seq.idx[1:], strict=False):
            sent = seq.text[start_index:end_index].strip()
            if not sent:
                continue
            s = Sentence(sent, start_index=start_index, end_index=end_index)
            s.detected_languages = self.detected_languages
            sentence_objects.append(s)
        return sentence_objects
