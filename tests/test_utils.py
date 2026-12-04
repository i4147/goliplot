import gzip
from pathlib import Path

import pytest

from goliplot.utils import _open, pretty_list


class TestOpen:
    def test_plain_text(self, tmp_path: Path):
        p = tmp_path / "plain.txt"
        p.write_text("hello", encoding="utf-8")
        with _open(p) as fh:
            assert fh.read() == "hello"

    def test_gzip(self, tmp_path: Path):
        p = tmp_path / "archived.txt.gz"
        with gzip.open(p, "wt", encoding="utf-8") as fh:
            fh.write("gzipped contents")
        with _open(p) as fh:
            assert fh.read() == "gzipped contents"

    def test_bz2(self, tmp_path: Path):
        import bz2

        p = tmp_path / "archived.txt.bz2"
        with bz2.open(p, "wt", encoding="utf-8") as fh:
            fh.write("bz2 contents")
        with _open(p) as fh:
            assert fh.read() == "bz2 contents"

    def test_tar_gz(self, tmp_path: Path):
        import io
        import tarfile

        p = tmp_path / "model.tar.gz"
        with tarfile.open(p, "w:gz") as tar:
            data = b"model payload"
            info = tarfile.TarInfo(name="model.bin")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        fh = _open(p)
        try:
            assert fh.read() == b"model payload"
        finally:
            fh.close()

    def test_file_object_passthrough(self, tmp_path: Path):
        p = tmp_path / "plain.txt"
        p.write_text("direct", encoding="utf-8")
        with p.open("r", encoding="utf-8") as fh:
            assert _open(fh).read() == "direct"


class TestPrettyList:
    def test_columns(self):
        text = pretty_list(["aa", "bb", "cc", "dd"], cols=2)
        lines = [line for line in text.split("\n") if line]
        assert len(lines) == 2
        assert "1. " in lines[0] and "3. " in lines[1]

    def test_truncation(self):
        text = pretty_list(["x" * 40], cols=3)
        assert "..." in text
        assert "x" * 40 not in text

    def test_accepts_str(self):
        # The original called .decode("utf-8") on these and crashed.
        assert pretty_list(["English"], cols=3)
