"""Text primitives: sequences, token sequences and lazy file readers.

This module modernizes the original ``goliplot.base``:

* :class:`Sequence` keeps its segmented-index API (``idx``) but is a proper
  slots class with type hints and sane exceptions (``TypeError`` for wrong
  types, ``ValueError`` for empty text).
* :class:`TokenSequence` fixes the integer-division bug in
  ``sliding_window`` (``width / 2`` raised ``TypeError`` on Python 3).
* :class:`TextFile` / :class:`TextFiles` use UTF-8 explicitly (the original
  relied on the locale's default encoding) and fix ``TextFiles`` overwriting
  its wrapped ``TextFile`` objects with raw strings.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
from itertools import islice
from pathlib import Path
from typing import Any

type Boundaries = list[int]
"""PEP 695 type alias: sorted character offsets that segment a Sequence."""

__all__ = ["Sequence", "TextFile", "TextFiles", "TokenSequence"]


class Sequence:
    """A text object that remembers segmentation boundaries.

    The boundaries ``idx`` are character offsets ``[0, e1, e2, ..., len]``;
    iterating the sequence yields the text between consecutive offsets.

    Example:
        >>> s = Sequence("One. Two.")
        >>> s.idx = [0, 4, 9]
        >>> [part.strip() for part in s]
        ['One.', 'Two.']
    """

    __slots__ = ("_text", "idx")

    def __init__(self, text: str) -> None:
        if not isinstance(text, str):
            msg = f"Sequence expects a str, got {type(text).__name__}"
            raise TypeError(msg)
        if not text:
            raise ValueError("This Sequence is Empty")
        self._text = text
        self.idx: Boundaries = [0, len(text)]

    @property
    def text(self) -> str:
        """The underlying, unsegmented text."""
        return self._text

    def __iter__(self) -> Iterator[str]:
        for start, end in zip(self.idx[:-1], self.idx[1:], strict=False):
            yield self.text[start:end]

    def tokens(self) -> list[str]:
        """Non-empty, whitespace-stripped segments of the sequence."""
        return [stripped for part in self if (stripped := part.strip())]

    def split(self, sequence: Sequence) -> Iterator[Sequence]:
        """Yield subsequences of ``self`` cut at the boundaries of ``sequence``.

        Both sequences must refer to the same underlying text — this is how
        word-level tokenizations are regrouped by sentence boundaries.
        Unlike the 15.10 series, the closing boundary offset is included so
        the final token of each span is never dropped.
        """
        major_idx = sequence.idx
        idx2 = 0
        for start, end in zip(major_idx[:-1], major_idx[1:], strict=False):
            if start >= end:
                continue  # empty span
            try:
                idx1 = self.idx.index(start, idx2)
                idx2 = self.idx.index(end, idx2)
            except ValueError:
                # Misaligned input (defensive); skip instead of crashing.
                continue
            seq = Sequence(self.text[start:end])
            offsets = [x - start for x in self.idx[idx1 : idx2 + 1]]
            if not offsets or offsets[0] != 0:
                offsets.insert(0, 0)
            if offsets[-1] != end - start:
                offsets.append(end - start)
            seq.idx = offsets
            yield seq

    def __len__(self) -> int:
        return len(self.idx) - 1

    def empty(self) -> bool:
        """True when the text contains no non-whitespace characters."""
        return not self.text.strip()

    def __str__(self) -> str:
        return "\n".join(self.tokens())

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.text!r}, idx={self.idx})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Sequence):
            return self.text == other.text and self.idx == other.idx
        return NotImplemented

    def __hash__(self) -> int:  # noqa: SIM901 — keep hashable alongside __eq__
        return hash((self.text, tuple(self.idx)))


class TokenSequence(list[str]):
    """A list of tokens with a sliding-window helper for feature extraction."""

    def sliding_window(self, width: int = 2, padding: str | None = None) -> Iterator[tuple[str, ...]]:
        """Yield windows of ``width`` consecutive tokens.

        When ``padding`` is given, the sequence is padded on both sides so the
        first and last tokens appear in ``width`` windows.
        """
        seq: list[str] = list(self)
        if padding:
            pad = [padding] * (width // 2)
            seq = pad + seq + pad
        args = [islice(seq, i, None) for i in range(width)]
        yield from zip(*args, strict=False)


class TextFile:
    """A lazily-buffered text file supporting ``peek`` and chunked iteration.

    ``file`` may be a path (:class:`str` or :class:`pathlib.Path`) or a file
    descriptor.  Text is always decoded as UTF-8 (with undecodable bytes
    replaced, matching the tolerant behavior of the original tooling).
    """

    def __init__(self, file: str | Path | int, delimiter: str = "\n") -> None:
        self.name: str = str(file)
        self.delimiter = delimiter
        self.open_file = open(file, "r", encoding="utf-8", errors="replace")  # noqa: SIM115
        self.buf = StringIO()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.name!r})"

    def iter_delimiter(self, byte_size: int = 8192) -> Iterator[str]:
        """Yield delimiter-terminated records regardless of delimiter length."""
        partial = ""
        while True:
            read_chars = self.read(byte_size)
            if not read_chars:
                break
            partial += read_chars
            lines = partial.split(self.delimiter)
            partial = lines.pop()
            for line in lines:
                yield line + self.delimiter
        if partial:
            yield partial

    def __iter__(self) -> Iterator[str]:
        yield from self.iter_delimiter()

    def iter_chunks(self, chunksize: int) -> Iterator[list[str]]:
        """Yield lists of ``chunksize`` records (the last one may be short)."""
        chunk: list[str] = []
        for i, line in enumerate(self):
            chunk.append(line)
            if i % chunksize == chunksize - 1:
                yield chunk
                chunk = []
        if chunk:
            yield chunk

    def apply(
        self,
        func: Callable[[list[str]], Any],
        workers: int = 1,
        job_size: int = 10_000,
    ) -> Iterator[Any]:
        """Map ``func`` over record chunks, optionally with a process pool.

        With ``workers > 1`` the callable must be picklable (module-level
        function), because :class:`concurrent.futures.ProcessPoolExecutor`
        is used — same contract as the 15.10 series.
        """
        if workers == 1:
            for lines in self.iter_chunks(job_size):
                yield func(lines)
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                yield from executor.map(func, self.iter_chunks(job_size))

    def _append_to_buf(self, contents: str) -> None:
        oldpos = self.buf.tell()
        self.buf.seek(0, os.SEEK_END)
        self.buf.write(contents)
        self.buf.seek(oldpos)

    def peek(self, size: int) -> str:
        """Read ``size`` chars without consuming them from the logical stream."""
        contents = self.open_file.read(size)
        self._append_to_buf(contents)
        return contents

    def read(self, size: int | None = None) -> str:
        """Read from the peeked buffer first, then from the file."""
        if size is None:
            return self.buf.read() + self.open_file.read()
        contents = self.buf.read(size)
        if len(contents) < size:
            contents += self.open_file.read(size - len(contents))
        return contents

    def readline(self) -> str:
        line = self.buf.readline()
        if not line.endswith("\n"):
            line += self.open_file.readline()
        return line

    def close(self) -> None:
        self.open_file.close()

    def __enter__(self) -> TextFile:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class TextFiles(TextFile):
    """A concatenation of several :class:`TextFile` objects, read lazily."""

    def __init__(self, files: list[TextFile | str | Path], delimiter: str = "\n") -> None:
        if not files:
            raise ValueError("TextFiles needs at least one file")
        # Fix: the original overwrote the TextFile wrappers with the raw
        # strings, so string inputs were unusable.
        self.files: list[TextFile] = [f if isinstance(f, TextFile) else TextFile(f) for f in files]
        self.delimiter = delimiter
        self.buf = StringIO()
        self.i = 0
        self.open_file = self.files[self.i].open_file

    def readline(self) -> str:
        raise NotImplementedError("Future work")

    def peek(self, size: int) -> str:
        self.open_file.seek(0)
        contents = self.open_file.read(size)
        self.open_file.seek(0)
        return contents

    def read(self, size: int | None = None) -> str:
        content = super().read(size)
        if not content and self.i < len(self.files) - 1:
            self.i += 1
            self.buf = StringIO()
            self.open_file = self.files[self.i].open_file
            return self.read(size)
        return content

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.files]
