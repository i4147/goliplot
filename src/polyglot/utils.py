"""Small helpers kept from the original package, cleaned up.

Removed in the modern edition: ``_print`` (plain ``print`` is fine on
Python 3), the ``copyreg`` method-pickling shims (methods pickle natively
since Python 3.5) and ``lang.decode("utf-8")`` calls that crashed
``pretty_list`` on Python 3.
"""

from __future__ import annotations

import bz2
import gzip
import tarfile
from io import BufferedReader, BytesIO
from pathlib import Path
from typing import Any

type PathLike = str | Path
"""PEP 695 type alias accepted by every goliplot file-opening helper."""

__all__ = ["_open", "pretty_list"]

_ARCHIVE_SUFFIXES = {".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2"}


def _open(file_: PathLike | BufferedReader, mode: str = "r") -> Any:
    """Open a path, transparently unwrapping compressed archives.

    * ``.gz`` / ``.bz2``: gzip / bzip2 text streams.
    * ``.tar[.gz|.bz2]``: the first member of the tar archive (this is how
      goliplot model archives were historically shipped).
    * anything else (including file objects): passed through unchanged.
    """
    if isinstance(file_, (str, Path)):
        path = Path(file_)
        suffixes = "".join(path.suffixes[-2:]).lower()
        if suffixes in _ARCHIVE_SUFFIXES:
            with tarfile.open(path) as archive:
                member = next((m for m in archive.getmembers() if m.isfile()), None)
                if member is None:
                    raise ValueError(f"Archive {path} contains no files")
                return BytesIO(archive.extractfile(member).read())  # type: ignore[union-attr]
        if suffixes.endswith(".gz"):
            opener: Any = gzip.open
        elif suffixes.endswith(".bz2"):
            opener = bz2.open
        else:
            return path.open(mode, encoding=None if "b" in mode else "utf-8")
        kwargs: dict[str, Any] = {}
        if "b" not in mode:
            mode = "rt"  # gzip/bz2 default to binary; force text
            kwargs = {"encoding": "utf-8"}
        return opener(path, mode, **kwargs)
    return file_


def pretty_list(items: list[str], cols: int = 3) -> str:
    """Format items in a numbered, column-aligned grid (3 columns by default)."""
    text: list[str] = []
    width = 24
    col_width = "{" + ":<" + str(width) + "} "
    for i, item in enumerate(items):
        lang = str(item)
        if len(lang) > width:
            lang = lang[: width - 3] + "..."
        text.append("{:>3}. ".format(i + 1))
        text.append(col_width.format(lang))
        if (i + 1) % cols == 0:
            text.append("\n")
    return "".join(text)
