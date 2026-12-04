"""Locate and load goliplot model files (embeddings, taggers, tables).

Model directories live under :data:`goliplot.data_path` (override with the
``POLYGLOT_DATA_PATH`` environment variable). Every loader is cached with
``functools.lru_cache`` — replacing the hand-rolled ``@memoize`` decorator of
the original package.
"""

from __future__ import annotations

import logging
import os
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._paths import data_path
from .downloader import Downloader, downloader
from .mapping import CountedVocabulary, Embedding
from .utils import PathLike, _open

logger = logging.getLogger(__name__)

goliplot_path: Path = data_path

resource_dir = {
    "cw_embeddings": "embeddings2",
    "sgns_embeddings": "sgns2",
    "visualization": "tsne2",
    "wiki_vocab": "counts2",
    "sentiment": "sentiment2",
}


class MissingModelError(ValueError):
    """A resource exists in the index but has not been downloaded."""


def locate_resource(name: str, lang: str, filter: str | None = None) -> Path:  # noqa: A002
    """Return the path of the model file for ``name``/``lang``."""
    task_dir = resource_dir.get(name, name)
    package_id = f"{task_dir}.{lang}"
    p = goliplot_path / task_dir / lang
    if not p.is_dir():
        try:
            status = downloader.status(package_id)
        except Exception:  # unreachable index / offline: treat as not installed
            status = None
        if status != Downloader.INSTALLED:
            raise MissingModelError(
                "This resource is available in the index but not downloaded, yet.\n"
                f"Try to run:\n\n    goliplot download {package_id}"
            )
    files = sorted(p.iterdir())
    if not files:
        raise MissingModelError(f"No model files found in {p}")
    return files[0]


@lru_cache(maxsize=None)
def load_embeddings(lang: str = "en", task: str = "embeddings", type: str = "cw") -> Embedding:  # noqa: A002
    src_dir = "_".join((type, task)) if type else task
    p = locate_resource(src_dir, lang)
    e = Embedding.load(p)
    if type == "cw":
        from .mapping import CaseExpander, DigitExpander

        e.apply_expansion(CaseExpander)
        e.apply_expansion(DigitExpander)
    if type == "sgns":
        from .mapping import CaseExpander

        e.apply_expansion(CaseExpander)
    return e


@lru_cache(maxsize=None)
def load_vocabulary(lang: str = "en", type: str = "wiki") -> CountedVocabulary:
    src_dir = f"{type}_vocab"
    p = locate_resource(src_dir, lang)
    return CountedVocabulary.from_vocabfile(p)


@lru_cache(maxsize=None)
def load_ner_model(lang: str = "en", version: str = "2") -> tuple:
    src_dir = f"ner{version}"
    p = locate_resource(src_dir, lang)
    fh = _open(p)
    try:
        return pickle.load(fh)
    except UnicodeDecodeError:
        fh.seek(0)
        return pickle.load(fh, encoding="latin1")


@lru_cache(maxsize=None)
def load_pos_model(lang: str = "en", version: str = "2") -> dict[str, np.ndarray]:
    src_dir = f"pos{version}"
    p = locate_resource(src_dir, lang)
    fh = _open(p)
    with fh:
        return dict(np.load(fh))


@lru_cache(maxsize=None)
def load_morfessor_model(lang: str = "en", version: str = "2"):
    try:
        import morfessor
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise MissingModelError(
            "Morfessor is required for morphology. Install it with:\n\n    pip install goliplot[morfessor]"
        ) from exc

    src_dir = f"morph{version}"
    p = locate_resource(src_dir, lang)
    fh = _open(p)
    data = fh.read()
    # Morfessor's IO routines prefer real file names, so spill to a temp copy
    # when we unwrapped a compressed archive.
    if hasattr(data, "read"):
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            io = morfessor.MorfessorIO()
            return io.read_any_model(tmp_path)
        finally:
            os.remove(tmp_path)
    io = morfessor.MorfessorIO()
    return io.read_any_model(p)


@lru_cache(maxsize=None)
def load_transliteration_table(lang: str = "en", version: str = "2") -> dict:
    src_dir = f"transliteration{version}"
    p = locate_resource(src_dir, lang)
    fh = _open(p)
    return pickle.load(fh)


__all__ = [
    "MissingModelError",
    "load_embeddings",
    "load_morfessor_model",
    "load_ner_model",
    "load_pos_model",
    "load_transliteration_table",
    "load_vocabulary",
    "locate_resource",
    "goliplot_path",
]

# Keep the type import referenced for API parity with annotations.
_ = PathLike
