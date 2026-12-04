"""Polyglot — a multilingual text toolkit, rebuilt for modern Python.

A modernized, dependency-light rewrite of Rami Al-Rfou's *goliplot* library
for Python 3.12+, tuned for Python 3.14 (PEP 695 type aliases, deferred
annotations, dataclass slots, pathlib everywhere).

Highlights versus the 15.10 series:

* **No required C dependencies.** ``PyICU`` and ``pycld2`` are optional
  extras; language detection and tokenization ship with pure-Python
  fallbacks that keep the original APIs working.
* **Fully typed** (``py.typed``) with modern ``X | None`` annotations.
* The only hard runtime dependency is ``numpy`` (embeddings and taggers).
"""

from importlib.metadata import PackageNotFoundError, version

from ._paths import data_path
from .base import Sequence, TextFile, TextFiles, TokenSequence
from .detect import Detector, Language

try:
    __version__ = version("goliplot")
except PackageNotFoundError:  # running from a source checkout
    __version__ = "2.0.0"

__author__ = "Rami Al-Rfou"
__email__ = "rmyeid@gmail.com"
__license__ = "MIT"

__all__ = [
    "Detector",
    "Language",
    "Sequence",
    "TextFile",
    "TextFiles",
    "TokenSequence",
    "data_path",
]

# ``goliplot.data_path`` must be defined before ``downloader``/``load`` are
# imported (they read it at import time). Importing ``.detect`` above is safe:
# it only pulls stdlib modules.
