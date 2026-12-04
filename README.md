# Polyglot 2.0 — multilingual NLP, rebuilt for modern Python

A modernized, dependency-light rewrite of Rami Al-Rfou's
[goliplot](https://github.com/aboSamoor/goliplot) library (the 15.10 series)
for **Python 3.12+**, tuned for **Python 3.14**.

Polyglot offers, in one package:

* **Language detection** — CLD2 (optional) or a built-in zero-dependency
  statistical detector.
* **Tokenization** — sentence and word segmentation via ICU (optional) or a
  built-in Unicode-aware regex engine.
* **Word embeddings** — load/scan/save embedding tables, nearest neighbors,
  word normalization, word2vec text/binary import.
* **POS tagging and NER chunking** — shallow neural taggers over embeddings.
* **Transliteration** — script rewriting from letter-alignment tables.
* **Morphology** — Morfessor segmentation (optional extra).
* **Sentiment** — polarity lexicons over embeddings.
* **A downloader** with a resumable, message-driven index and an interactive
  shell for the model repository.

## Why a rewrite

The original package is from 2015: it required `six`, PyICU and pycld2 (all
C extensions that age badly), imported `nltk`/`json`/`ElementTree` without
importing them (instant `NameError`s), and carried several py2-isms that
either crashed or silently misbehaved on Python 3. This edition keeps the
public API but makes the heavy C libraries **optional extras** and ships
pure-Python fallbacks, so `pip install goliplot` works everywhere, while
installing the extras restores the original high-quality backends.

## Installation

```bash
pip install goliplot            # core: numpy is the only hard dependency
pip install "goliplot[icu]"     # + PyICU tokenization backend
pip install "goliplot[cld2]"    # + the original CLD2 detection backend
pip install "goliplot[morfessor]"  # + morphology support
pip install "goliplot[all]"     # everything
```

## Quickstart

```python
from goliplot.text import Text, Word

blob = Text("Beautiful is better than ugly. Explicit is better than implicit.")

print(blob.language.name)  # English
print(blob.detected_languages)  # top-3 predictions with confidence
print(blob.words[:5])  # tokenized words
print(blob.sentences)  # Sentence objects with indexes
print([str(s) for s in blob.sentences])

word = Word("loving", language="en")
print(word.morphemes)  # requires goliplot[morfessor] + models
```

Detection and tokenization need no models at all:

```python
from goliplot.detect import Detector
from goliplot.tokenize import SentenceTokenizer, WordTokenizer

print(Detector("Dies ist ein kurzer deutscher Satz.").language.name)  # German

sent = SentenceTokenizer(locale="en").transform  # Sequence -> Sequence
words = WordTokenizer(locale="en").transform
from goliplot.base import Sequence

for piece in words.transform(sent(Sequence("Hello world. How are you?"))).tokens():
    print(piece)
```

## Command line

```bash
goliplot detect < input.txt
goliplot tokenize --only-sent < input.txt
goliplot download embeddings2.en pos2.en ner2.en sentiment2.en
goliplot pos --lang en < input.txt
goliplot ner --lang en < input.txt
goliplot sentiment --lang en < input.txt
goliplot transliteration --lang en --target en < input.txt
goliplot count --most-freq 20 < input.txt
```

Model resources are stored under `~/goliplot_data` by default; override the
location with the `POLYGLOT_DATA_PATH` environment variable (the original
`data_path = "~/"` string that the downloader iterated character-by-character
is gone). The model index URL can be overridden with `POLYGLOT_INDEX_URL`.

## What changed from 15.10.03

### Dependencies

| Concern | 15.10 | 2.0 |
| --- | --- | --- |
| py2/py3 shims | `six` everywhere | removed |
| Language detection | required `pycld2` (C) | optional extra + pure-Python fallback |
| Tokenization | required `PyICU` (C) | optional extra + regex fallback |
| Morphology | required `morfessor` | optional extra with a clear error message |
| Embeddings / taggers | `numpy` | `numpy >= 1.26` (numpy 2.0 compatible) |
| `np.fromstring` | removed upstream | `np.frombuffer` |

### Bugs fixed

* `TextFiles.__init__` overwrote its `TextFile` wrappers with raw strings.
* `Downloader.status()` returned `None` for a foreign `download_dir`.
* `Downloader.supported_language()` was missing its `self` parameter.
* `TokenSequence.sliding_window` used `width / 2` (float) → `TypeError`.
* `text.py`: `defaultdict`/`json` used without importing; `Chunk` referenced
  an undefined `sentence`; `Sentence.dict` read non-existent attributes;
  `polarity` divided by zero; NE sentiment used only the first polarized
  word.
* `Transliterator.transliterate` discarded the encoder's output — chained
  transliteration between two non-English languages now works
  (`decoder(encoder(word))`).
* `tokenize.Breaker` passed the literal `"locale"` to ICU.
* The CLI `sentiment` subcommand was parsed but never wired to a handler.
* The downloader now guards against zip-slip when extracting archives.

### Removed

* `six`, `mixins.py`, `decorators.py` (replaced by `functools.cached_property`
  and `functools.lru_cache`), the `copyreg` method-pickling shim, the
  maintainer-only XML index builder and tkinter GUI, `BaseBlob.correct()`
  (required nltk, which was never imported → always `NameError`), and the
  broken `tokenize()`/`np_counts` members of `BaseBlob`.

### Modern Python features used

* PEP 695 type aliases (`type WordCount = dict[str, int]`) and `X | None`
  annotations throughout; `py.typed` shipped for downstream type checking.
* `dataclass(slots=True)` for `Package`, `Collection`, `Language` and the
  downloader messages.
* `functools.cached_property` / `lru_cache` instead of hand-rolled caches.
* `pathlib.Path` for all filesystem access; f-strings; `zip(..., strict=)`;
  walrus expressions.

## Development

```bash
git clone <this repo> && cd goliplot
pip install -e ".[test]"
pytest
```

## License

MIT — © 2014 Rami Al-Rfou, © 2026 Polyglot Contributors. See [LICENSE](LICENSE).
