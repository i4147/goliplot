import zipfile
from pathlib import Path
from urllib.error import URLError

import pytest

from goliplot import downloader as downloader_module
from goliplot.downloader import (
    Collection,
    Downloader,
    DownloaderShell,
    ErrorMessage,
    Package,
    _unzip_iter,
    is_writable,
)

NO_NETWORK = URLError("no network in unit tests")


@pytest.fixture()
def offline(monkeypatch):
    """Make every urlopen call fail fast so tests never touch the network."""
    monkeypatch.setattr(downloader_module, "urlopen", _raise_no_network)


def _raise_no_network(*args, **kwargs):
    raise NO_NETWORK


class TestPackage:
    def test_fromcsobj(self):
        pkg = Package.fromcsobj(
            {
                "id": "goliplot-data/embeddings2/en/en.tar.bz2",
                "name": "embeddings2/en/en.tar.bz2",
                "mediaLink": "https://example.org/embeddings2/en/en.tar.bz2",
                "size": "1234",
            }
        )
        assert pkg.id == "embeddings2.en"
        assert pkg.task == "embeddings2"
        assert pkg.language == "en"
        assert pkg.size == 1234
        assert pkg.url.startswith("https://")

    def test_ordering(self):
        assert Package(id="a", url="u") < Package(id="b", url="u")


class TestCollection:
    def test_defaults(self):
        c = Collection(id="LANG:en", children=[])
        assert c.name == "LANG:en"
        assert repr(c).startswith("<Collection")


class TestHelpers:
    def test_is_writable(self, tmp_path: Path):
        p = tmp_path / "dir"
        p.mkdir()
        assert is_writable(p)
        assert not is_writable(tmp_path / "missing")

    def test_unzip_guard_against_zip_slip(self, tmp_path: Path):
        archive = tmp_path / "evil.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("good.txt", "fine")
            zf.writestr("../escape.txt", "should not escape")
        messages = list(_unzip_iter(archive, tmp_path / "out", verbose=False))
        assert not any(isinstance(m, ErrorMessage) for m in messages)
        assert (tmp_path / "out" / "good.txt").exists()
        assert not (tmp_path / "escape.txt").exists()


class TestDownloader:
    def make_downloader(self, tmp_path: Path) -> Downloader:
        d = Downloader(download_dir=tmp_path / "data")
        d._download_dir.mkdir(parents=True, exist_ok=True)
        return d

    def test_default_download_dir_fallback(self, monkeypatch, tmp_path: Path):
        # First candidate (data_path) missing -> fall back to ~/goliplot_data.
        monkeypatch.setattr(downloader_module, "data_path", tmp_path / "missing")
        (tmp_path / "goliplot_data").mkdir()
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        d = Downloader(download_dir=tmp_path / "unused")
        assert d.default_download_dir() == tmp_path / "goliplot_data"

    def test_status_pkg_not_installed(self, tmp_path: Path):
        d = self.make_downloader(tmp_path)
        pkg = Package(id="morph2.en", url="u", subdir="morph2", filename="morph2/en.zip", size=100)
        assert d.status(pkg) == Downloader.NOT_INSTALLED

    def test_status_pkg_installed_and_stale(self, tmp_path: Path):
        d = self.make_downloader(tmp_path)
        pkg = Package(id="morph2.en", url="u", subdir="morph2", filename="morph2/en.zip", size=100)
        target = tmp_path / "data" / "morph2" / "en.zip"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * 100)
        assert d.status(pkg) == Downloader.INSTALLED
        target.write_bytes(b"x" * 50)
        d.clear_status_cache()
        assert d.status(pkg) == Downloader.STALE

    def test_status_foreign_download_dir_returns_value(self, tmp_path: Path):
        # Regression: the original forgot `return` on this branch.
        d = self.make_downloader(tmp_path)
        other = tmp_path / "elsewhere"
        other.mkdir()
        pkg = Package(id="morph2.en", url="u", subdir="morph2", filename="morph2/en.zip", size=100)
        assert d.status(pkg, other) == Downloader.NOT_INSTALLED

    def test_get_collection_unknown_lang(self, tmp_path: Path, offline):
        d = self.make_downloader(tmp_path)
        with pytest.raises(Exception):  # LanguageNotSupported
            d.get_collection(lang="xx")

    def test_download_error_halts(self, tmp_path: Path, offline):
        d = self.make_downloader(tmp_path)
        assert d.download("nonexistent.package", quiet=True) is False

    def test_url_property(self, tmp_path: Path):
        d = self.make_downloader(tmp_path)
        assert d.url  # default or env-provided


class TestDownloaderShell:
    def test_menu_instantiable(self, tmp_path: Path):
        shell = DownloaderShell(Downloader(download_dir=tmp_path))
        assert shell._ds is not None
