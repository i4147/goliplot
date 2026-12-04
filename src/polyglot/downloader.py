"""Download goliplot resources and models.

The public surface (``Downloader``, ``Package``, ``Collection``, the message
classes, the ``downloader`` singleton and the interactive shell) is kept from
the 15.10 series. Internal modernizations:

* :mod:`urllib.request` everywhere (the hand-rolled ``HTTPSConnection`` is
  gone), ``pathlib`` paths, and a zip-slip-guarded extractor.
* Bug fixes: ``status()`` silently returned ``None`` for a foreign download
  directory; ``supported_language()`` was missing ``self``; collection
  package listings were non-deterministic; the default data directory
  iterated the string ``"~/"`` character by character.
* The maintainer-only XML index builder and the tkinter GUI were removed
  (both referenced modules that were never imported and crashed at runtime).
"""

from __future__ import annotations

import itertools
import logging
import os
import stat
import sys
import textwrap
import threading
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import md5  # noqa: F401 (kept for mirror-side tooling)
from json import loads
from os import path
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import urlopen

from ._paths import data_path
from .detect.langids import isoLangs
from .utils import pretty_list

logger = logging.getLogger(__name__)

__all__ = [
    "Collection",
    "Downloader",
    "DownloaderShell",
    "LanguageNotSupported",
    "Package",
    "TaskNotSupported",
    "download_shell",
    "downloader",
    "update",
]


class ExceptionBase(Exception):
    pass


class LanguageNotSupported(ExceptionBase):
    pass


class TaskNotSupported(ExceptionBase):
    pass


def is_writable(p: Path | str) -> bool:
    """True if ``p`` exists and the current user can write to it."""
    if not os.path.exists(p):
        return False
    if hasattr(os, "getuid"):
        statdata = os.stat(p)
        perm = stat.S_IMODE(statdata.st_mode)
        if perm & 0o002:
            return True
        if statdata.st_uid == os.getuid() and (perm & 0o200):
            return True
        if (statdata.st_gid in [os.getgid()] + os.getgroups()) and (perm & 0o020):
            return True
        return False
    return True


def _path_from(parent: str, child: str) -> list[str]:
    if os.path.split(parent)[1] == "":
        parent = os.path.split(parent)[0]
    parts: list[str] = []
    while parent != child:
        child, dirname = os.path.split(child)
        parts.insert(0, dirname)
        assert os.path.split(child)[0] != child
    return parts


@dataclass(slots=True)
class Package:
    """A downloadable model or corpus archive."""

    id: str
    url: str
    name: str | None = None
    subdir: str = ""
    size: int = 0
    filename: str = ""
    task: str = ""
    language: str = ""
    unzipped_size: int = 0
    attrs: dict | None = None

    def __post_init__(self) -> None:
        if self.name is None:
            self.name = self.id
        self.size = int(self.size)

    @classmethod
    def fromcsobj(cls, csobj: dict) -> Package:
        """Build a Package from a Google Cloud Storage object listing."""
        attrs = csobj
        id_ = attrs["id"].split(path.sep)
        package_id = ".".join(id_[1:3])
        name = attrs["name"].replace(path.sep, ".")
        subdir = path.dirname(attrs["name"])
        url = attrs["mediaLink"]
        size = attrs["size"]
        filename = attrs["name"]
        task = subdir.split(path.sep)[0]
        language = subdir.split(path.sep)[1]
        return cls(
            id=package_id,
            name=name,
            subdir=subdir,
            url=url,
            size=size,
            filename=filename,
            task=task,
            language=language,
            attrs=attrs,
        )

    def __lt__(self, other: Package) -> bool:
        return self.id < other.id

    def __repr__(self) -> str:
        return f"<Package {self.id}>"


@dataclass(slots=True)
class Collection:
    """A group of packages (per language or per task)."""

    id: str
    name: str | None = None
    children: list = field(default_factory=list)
    packages: list | None = None

    def __post_init__(self) -> None:
        if self.name is None:
            self.name = self.id

    def __lt__(self, other: Collection) -> bool:
        return self.id < other.id

    def __repr__(self) -> str:
        return f"<Collection {self.id}>"


# ---------------------------------------------------------------- messages


@dataclass(slots=True)
class DownloaderMessage:
    pass


@dataclass(slots=True)
class StartCollectionMessage(DownloaderMessage):
    collection: Collection


@dataclass(slots=True)
class FinishCollectionMessage(DownloaderMessage):
    collection: Collection


@dataclass(slots=True)
class StartPackageMessage(DownloaderMessage):
    package: Package


@dataclass(slots=True)
class FinishPackageMessage(DownloaderMessage):
    package: Package


@dataclass(slots=True)
class StartDownloadMessage(DownloaderMessage):
    package: Package


@dataclass(slots=True)
class FinishDownloadMessage(DownloaderMessage):
    package: Package


@dataclass(slots=True)
class StartUnzipMessage(DownloaderMessage):
    package: Package


@dataclass(slots=True)
class FinishUnzipMessage(DownloaderMessage):
    package: Package


@dataclass(slots=True)
class UpToDateMessage(DownloaderMessage):
    package: Package


@dataclass(slots=True)
class StaleMessage(DownloaderMessage):
    package: Package


@dataclass(slots=True)
class ErrorMessage(DownloaderMessage):
    package: Package | None
    message: str | Exception

    def __post_init__(self) -> None:
        if isinstance(self.message, Exception):
            self.message = str(self.message)


@dataclass(slots=True)
class ProgressMessage(DownloaderMessage):
    progress: float


@dataclass(slots=True)
class SelectDownloadDirMessage(DownloaderMessage):
    download_dir: str


# ------------------------------------------------------------- downloader


class Downloader:
    """Download and manage goliplot models from an index server."""

    INDEX_TIMEOUT = 60 * 60
    """Seconds before the cached index is considered stale."""

    DEFAULT_SOURCE = "mirror"
    """'mirror' (an ``index.json`` under ``DEFAULT_URL``) or 'google'
    (a Google Cloud Storage bucket name)."""

    DEFAULT_URL = "http://whoisbigger.com/goliplot/"
    """Default index server; override with ``POLYGLOT_INDEX_URL``."""

    INSTALLED = "installed"
    NOT_INSTALLED = "not installed"
    STALE = "out of date"
    PARTIAL = "partial"

    LANG_PREFIX = "LANG:"
    TASK_PREFIX = "TASK:"

    def __init__(
        self, server_index_url: str | None = None, source: str | None = None, download_dir: Path | str | None = None
    ) -> None:
        self._url = server_index_url or os.environ.get("POLYGLOT_INDEX_URL", self.DEFAULT_URL)
        self._source = source or self.DEFAULT_SOURCE
        self._collections: dict[str, Collection] = {}
        self._packages: dict[str, Package] = {}
        self._download_dir = Path(download_dir) if download_dir else None
        self._index = None
        self._index_timestamp: float | None = None
        self._status_cache: dict[str, str] = {}
        self._errors = False
        self._lock = threading.Lock()
        if self._download_dir is None:
            self._download_dir = self.default_download_dir()

    # ---------------------------------------------------------- listing

    def list(
        self,
        download_dir=None,
        show_packages: bool = False,
        show_collections: bool = True,
        header: bool = True,
        more_prompt: bool = False,
        skip_installed: bool = False,
    ) -> None:
        lines = 0
        if download_dir is None:
            download_dir = self._download_dir
            print(f"Using default data directory ({download_dir})")
        if header:
            print("=" * (26 + len(self._url)))
            print(f" Data server index for <{self._url}>")
            print("=" * (26 + len(self._url)))
            lines += 3
        stale = partial = False
        categories = []
        if show_packages:
            categories.append("packages")
        if show_collections:
            categories.append("collections")
        for category in categories:
            print(f"{category.capitalize()}:")
            lines += 1
            for info in sorted(getattr(self, category)(), key=str):
                status = self.status(info, download_dir)
                if status == self.INSTALLED and skip_installed:
                    continue
                if status == self.STALE:
                    stale = True
                if status == self.PARTIAL:
                    partial = True
                prefix = {self.INSTALLED: "*", self.STALE: "-", self.PARTIAL: "P", self.NOT_INSTALLED: " "}[status]
                name = textwrap.fill("-" * 27 + (info.name or info.id), 75, subsequent_indent=27 * " ")[27:]
                print(f"  [{prefix}] {info.id.ljust(20, '.')} {name}")
                lines += len(name.split("\n"))
                if more_prompt and lines > 20:
                    user_input = input("Hit Enter to continue: ")
                    if user_input.lower() in ("x", "q"):
                        return
                    lines = 0
            print()
        msg = "([*] marks installed packages"
        if stale:
            msg += "; [-] marks out-of-date or corrupt packages"
        if partial:
            msg += "; [P] marks partially installed collections"
        print(textwrap.fill(msg + ")", subsequent_indent=" ", width=76))

    def packages(self) -> list[Package]:
        self._update_index()
        return list(self._packages.values())

    def corpora(self) -> list[Package]:
        self._update_index()
        return [pkg for pkg in self._packages.values() if pkg.subdir == "corpora"]

    def models(self) -> list[Package]:
        self._update_index()
        return [pkg for pkg in self._packages.values() if pkg.subdir != "corpora"]

    def collections(self) -> list[Collection]:
        self._update_index()
        return list(self._collections.values())

    # --------------------------------------------------------- download

    def _info_or_id(self, info_or_id):
        if isinstance(info_or_id, str):
            return self.info(info_or_id)
        return info_or_id

    def incr_download(self, info_or_id, download_dir=None, force: bool = False):
        """Generator of download progress messages."""
        if download_dir is None:
            download_dir = self._download_dir
            yield SelectDownloadDirMessage(str(download_dir))

        if isinstance(info_or_id, (list, tuple)):
            yield from self._download_list(info_or_id, download_dir, force)
            return

        try:
            info = self._info_or_id(info_or_id)
        except (OSError, ValueError) as e:
            yield ErrorMessage(None, f"Error loading {info_or_id}: {e}")
            return

        if isinstance(info, Collection):
            yield StartCollectionMessage(info)
            for msg in self.incr_download(info.children, download_dir, force):
                yield msg
            yield FinishCollectionMessage(info)
        else:
            yield from self._download_package(info, download_dir, force)

    def _num_packages(self, item) -> int:
        if isinstance(item, Package):
            return 1
        return len(item.packages)

    def _download_list(self, items, download_dir, force):
        for i in range(len(items)):
            try:
                items[i] = self._info_or_id(items[i])
            except (OSError, ValueError) as e:
                yield ErrorMessage(items[i], e)
                return

        num_packages = sum(self._num_packages(item) for item in items)
        progress = 0
        for item in items:
            if isinstance(item, Package):
                delta = 1.0 / num_packages
            else:
                delta = float(len(item.packages)) / num_packages
            for msg in self.incr_download(item, download_dir, force):
                if isinstance(msg, ProgressMessage):
                    yield ProgressMessage(progress + msg.progress * delta)
                else:
                    yield msg
            progress += 100 * delta

    def _download_package(self, info: Package, download_dir, force: bool):
        yield StartPackageMessage(info)
        yield ProgressMessage(0)

        status = self.status(info, download_dir)
        if not force and status == self.INSTALLED:
            yield UpToDateMessage(info)
            yield ProgressMessage(100)
            yield FinishPackageMessage(info)
            return

        self._status_cache.pop(info.id, None)

        filepath = Path(download_dir) / info.filename
        if os.path.exists(filepath):
            if status == self.STALE:
                yield StaleMessage(info)
            os.remove(filepath)

        target_dir = Path(download_dir) / info.subdir
        target_dir.mkdir(parents=True, exist_ok=True)

        yield StartDownloadMessage(info)
        yield ProgressMessage(5)
        try:
            with urlopen(info.url, timeout=120) as infile, open(filepath, "wb") as outfile:
                num_blocks = max(1, float(info.size) / (1024 * 16))
                for block in itertools.count():
                    s = infile.read(1024 * 16)
                    outfile.write(s)
                    if not s:
                        break
                    if block % 2 == 0:
                        yield ProgressMessage(min(80, 5 + 75 * (block / num_blocks)))
        except OSError as e:
            yield ErrorMessage(info, f"Error downloading {info.id!r} from <{info.url}>:\n  {e}")
            return
        yield FinishDownloadMessage(info)
        yield ProgressMessage(80)

        if info.filename.endswith(".zip"):
            zipdir = Path(download_dir) / info.subdir
            if getattr(info, "unzip", True) or os.path.exists(zipdir / info.id):
                yield StartUnzipMessage(info)
                for msg in _unzip_iter(filepath, zipdir, verbose=False):
                    msg.package = info
                    yield msg
                yield FinishUnzipMessage(info)

        yield FinishPackageMessage(info)

    def download(
        self,
        info_or_id=None,
        download_dir=None,
        quiet: bool = False,
        force: bool = False,
        prefix: str = "[goliplot_data] ",
        halt_on_error: bool = True,
        raise_on_error: bool = False,
    ) -> bool:
        """Download a package, a collection, or launch the interactive shell."""
        if info_or_id is None:
            if download_dir is not None:
                self._download_dir = Path(download_dir)
            self._interactive_download()
            return True

        def show(s: str, prefix2: str = "") -> None:
            print(textwrap.fill(s, initial_indent=prefix + prefix2, subsequent_indent=prefix + prefix2 + " " * 4))

        for msg in self.incr_download(info_or_id, download_dir, force):
            if isinstance(msg, ErrorMessage):
                show(msg.message)
                if raise_on_error:
                    raise ValueError(msg.message)
                if halt_on_error:
                    return False
                self._errors = True
                if not quiet:
                    print("Error installing package. Retry? [n/y/e]")
                    choice = input().strip()
                    if choice in ("y", "Y"):
                        if not self.download(
                            msg.package.id, download_dir, quiet, force, prefix, halt_on_error, raise_on_error
                        ):
                            return False
                    elif choice in ("e", "E"):
                        return False

            if not quiet:
                if isinstance(msg, StartCollectionMessage):
                    show(f"Downloading collection {msg.collection.id!r}")
                    prefix += "   | "
                    print(prefix)
                elif isinstance(msg, FinishCollectionMessage):
                    print(prefix)
                    prefix = prefix[:-4]
                    if self._errors:
                        show(f"Downloaded collection {msg.collection.id!r} with errors")
                    else:
                        show(f"Done downloading collection {msg.collection.id}")
                elif isinstance(msg, StartPackageMessage):
                    show(f"Downloading package {msg.package.id} to {download_dir}...")
                elif isinstance(msg, UpToDateMessage):
                    show(f"Package {msg.package.id} is already up-to-date!", "  ")
                elif isinstance(msg, StartUnzipMessage):
                    show(f"Unzipping {msg.package.filename}.", "  ")
                elif isinstance(msg, SelectDownloadDirMessage):
                    download_dir = msg.download_dir
        return True

    # ----------------------------------------------------------- status

    def is_stale(self, info_or_id, download_dir=None) -> bool:
        return self.status(info_or_id, download_dir) == self.STALE

    def is_installed(self, info_or_id, download_dir=None) -> bool:
        return self.status(info_or_id, download_dir) == self.INSTALLED

    def clear_status_cache(self, id: str | None = None) -> None:  # noqa: A002
        if id is None:
            self._status_cache.clear()
        else:
            self._status_cache.pop(id, None)

    def status(self, info_or_id, download_dir=None) -> str:
        if download_dir is None:
            download_dir = self._download_dir
        info = self._info_or_id(info_or_id)

        if isinstance(info, Collection):
            pkg_status = [self.status(pkg.id) for pkg in info.packages]
            if self.STALE in pkg_status:
                return self.STALE
            if self.PARTIAL in pkg_status:
                return self.PARTIAL
            if self.INSTALLED in pkg_status and self.NOT_INSTALLED in pkg_status:
                return self.PARTIAL
            if self.NOT_INSTALLED in pkg_status:
                return self.NOT_INSTALLED
            return self.INSTALLED

        filepath = Path(download_dir) / info.filename
        # Fix: the original computed the status but forgot to return it when
        # the caller passed a foreign download_dir.
        if Path(download_dir) != self._download_dir:
            return self._pkg_status(info, filepath)
        if info.id not in self._status_cache:
            self._status_cache[info.id] = self._pkg_status(info, filepath)
        return self._status_cache[info.id]

    def _pkg_status(self, info: Package, filepath: Path) -> str:
        if not os.path.exists(filepath):
            return self.NOT_INSTALLED
        try:
            filestat = os.stat(filepath)
        except OSError:
            return self.NOT_INSTALLED
        if filestat.st_size != int(info.size):
            return self.STALE

        if str(filepath).endswith(".zip"):
            unzipdir = Path(str(filepath)[:-4])
            if not os.path.exists(unzipdir):
                return self.INSTALLED
            if not os.path.isdir(unzipdir):
                return self.STALE
            unzipped_size = sum(os.stat(os.path.join(d, f)).st_size for d, _, files in os.walk(unzipdir) for f in files)
            if unzipped_size != info.unzipped_size:
                return self.STALE

        return self.INSTALLED

    def update(self, quiet: bool = False, prefix: str = "[goliplot_data] ") -> None:
        self.clear_status_cache()
        for pkg in self.packages():
            if self.status(pkg) == self.STALE:
                self.download(pkg, quiet=quiet, prefix=prefix)

    # ------------------------------------------------------------ index

    def _update_index(self, url: str | None = None) -> None:
        with self._lock:
            if not (self._index is None or url is not None or time.time() - self._index_timestamp > self.INDEX_TIMEOUT):
                return

            self._url = url or self._url
            source = self._source
            assert source in ("google", "mirror"), f"unknown source {source}"

            if source == "google":
                request_url = f"https://www.googleapis.com/storage/v1/b/{self._url}/o"
            else:
                request_url = urljoin(self._url, "index.json")
            with urlopen(request_url, timeout=60) as response:
                data = loads(response.read().decode("utf-8"))

            self._index_timestamp = time.time()
            objs = data.get("items", [])

            packages = [Package.fromcsobj(p) for p in objs]
            self._packages = {p.id: p for p in packages}

            langs: dict[str, list[Package]] = defaultdict(list)
            tasks: dict[str, list[Package]] = defaultdict(list)
            for package in self._packages.values():
                langs[package.language].append(package)
                tasks[package.task].append(package)

            collections: list[Collection] = []
            for lang, children in langs.items():
                name1 = isoLangs.get(lang, {}).get("name")
                if name1:
                    name = name1
                else:
                    name = lang
                collection_id = f"{Downloader.LANG_PREFIX}{lang}"
                collections.append(
                    Collection(id=collection_id, name=f"{name:<20} packages and models", children=children)
                )

            for task, children in tasks.items():
                collections.append(Collection(id=f"{Downloader.TASK_PREFIX}{task}", name=task, children=children))

            self._collections = {c.id: c for c in collections}

            for collection in self._collections.values():
                collection.children = [
                    self._packages.get(child, self._collections.get(child, child)) if isinstance(child, str) else child
                    for child in collection.children
                ]
                packages_map: dict[str, Package] = {}
                queue = list(collection.children)
                for child in queue:
                    if isinstance(child, Collection):
                        queue.extend(child.children)
                    else:
                        packages_map[child.id] = child
                # Fix: deterministic ordering (the original relied on dict view order).
                collection.packages = [packages_map[k] for k in sorted(packages_map)]

            self._status_cache.clear()

    def index(self):
        self._update_index()
        return self._index

    def info(self, id: str):  # noqa: A002
        if id in self._packages:
            return self._packages[id]
        if id in self._collections:
            return self._collections[id]
        self._update_index()
        if id in self._packages:
            return self._packages[id]
        if id in self._collections:
            return self._collections[id]
        raise ValueError(f"Package {id!r} not found in index")

    def get_collection(self, lang: str | None = None, task: str | None = None) -> Collection:
        if lang:
            id = f"{Downloader.LANG_PREFIX}{lang}"  # noqa: A001
        elif task:
            id = f"{Downloader.TASK_PREFIX}{task}"
        else:
            raise ValueError("You should pass either the task or the lang")
        try:
            return self.info(id)
        except ValueError:
            if lang:
                raise LanguageNotSupported(f"Language {id} is not supported") from None
            raise TaskNotSupported(f"Task {id} is not supported") from None

    def supported_language(self, lang: str) -> bool:
        # Fix: the original defined this without a `self` parameter.
        try:
            self.get_collection(lang=lang)
            return True
        except LanguageNotSupported:
            return False

    def supported_languages(self, task: str | None = None) -> list[str]:
        if task:
            collection = self.get_collection(task=task)
            names = []
            for x in collection.packages or []:
                lang_code = x.id.split(".")[1]
                entry = isoLangs.get(lang_code)
                names.append(entry["name"] if entry else lang_code)
            return names
        return [x.name.split()[0] for x in self.collections() if Downloader.LANG_PREFIX in x.id]

    def supported_languages_table(self, task: str, cols: int = 3) -> str:
        languages = self.supported_languages(task)
        return pretty_list(languages, cols)

    def supported_tasks(self, lang: str | None = None) -> list[str]:
        if lang:
            collection = self.get_collection(lang=lang)
            return [x.id.split(".")[0] for x in collection.packages or []]
        return [x.name.split()[0] for x in self.collections() if Downloader.TASK_PREFIX in x.id]

    # ------------------------------------------------------ properties

    @property
    def url(self) -> str:
        return self._url

    @url.setter
    def url(self, url: str) -> None:
        original_url = self._url
        try:
            self._update_index(url)
        except Exception:
            self._url = original_url
            raise

    def default_download_dir(self) -> Path:
        """First writable candidate among the standard data locations."""
        for dir_ in (data_path, Path.home() / "goliplot_data"):
            if os.path.exists(dir_) and is_writable(dir_):
                return Path(dir_)
        if sys.platform == "win32" and "APPDATA" in os.environ:
            return Path(os.environ["APPDATA"]) / "goliplot_data"
        homedir = os.path.expanduser("~/")
        if homedir == "~/":
            raise ValueError("Could not find a default download directory")
        return Path(homedir) / "goliplot_data"

    @property
    def download_dir(self) -> Path:
        return self._download_dir

    @download_dir.setter
    def download_dir(self, download_dir) -> None:
        self._download_dir = Path(download_dir)
        self._status_cache.clear()

    def _interactive_download(self) -> None:
        DownloaderShell(self).run()


class DownloaderShell:
    """Simple interactive downloader menu (``goliplot download`` w/o args)."""

    def __init__(self, dataserver: Downloader) -> None:
        self._ds = dataserver

    def _simple_interactive_menu(self, *options: str) -> None:
        print("-" * 75)
        spc = (68 - sum(len(o) for o in options)) // (len(options) - 1) * " "
        print("  " + spc.join(options))
        print("-" * 75)

    def run(self) -> None:
        print("Polyglot Downloader")
        while True:
            self._simple_interactive_menu("d) Download", "l) List", "u) Update", "c) Config", "h) Help", "q) Quit")
            user_input = input("Downloader> ").strip()
            if not user_input:
                print()
                continue
            command = user_input.lower().split()[0]
            args = user_input.split()[1:]
            try:
                if command == "l":
                    print()
                    self._ds.list(self._ds.download_dir, header=False, more_prompt=True)
                elif command == "h":
                    self._simple_interactive_help()
                elif command == "c":
                    self._simple_interactive_config()
                elif command in ("q", "x"):
                    return
                elif command == "d":
                    self._simple_interactive_download(args)
                elif command == "u":
                    self._simple_interactive_update()
                else:
                    print(f"Command {user_input!r} unrecognized")
            except HTTPError as e:
                print(f"Error reading from server: {e}")
            except URLError as e:
                print(f"Error connecting to server: {e.reason}")
            print()

    def _simple_interactive_download(self, args: list[str]) -> None:
        if args:
            for arg in args:
                try:
                    self._ds.download(arg, prefix="  ")
                except (OSError, ValueError) as e:
                    print(e)
        else:
            while True:
                print()
                print("Download which package (l=list; x=cancel)?")
                user_input = input("  Identifier> ")
                if user_input.lower() == "l":
                    self._ds.list(self._ds.download_dir, header=False, more_prompt=True, skip_installed=True)
                    continue
                if user_input.lower() in ("x", "q", ""):
                    return
                if user_input:
                    for id_ in user_input.split():
                        try:
                            self._ds.download(id_, prefix="  ")
                        except (OSError, ValueError) as e:
                            print(e)
                    break

    def _simple_interactive_update(self) -> None:
        while True:
            stale_packages = []
            for info in sorted(self._ds.packages(), key=str):
                if self._ds.status(info) == self._ds.STALE:
                    stale_packages.append((info.id, info.name))
            print()
            if stale_packages:
                print("Will update following packages (o=ok; x=cancel)")
                for pid, pname in stale_packages:
                    name = textwrap.fill("-" * 27 + str(pname), 75, subsequent_indent=27 * " ")[27:]
                    print(f"  [ ] {pid.ljust(20, '.')} {name}")
                print()
                user_input = input("  Identifier> ")
                if user_input.lower() == "o":
                    for pid, _pname in stale_packages:
                        try:
                            self._ds.download(pid, prefix="  ")
                        except (OSError, ValueError) as e:
                            print(e)
                    break
                if user_input.lower() in ("x", "q", ""):
                    return
            else:
                print("Nothing to update.")
                return

    def _simple_interactive_help(self) -> None:
        print()
        print("Commands:")
        print("  d) Download a package or collection   u) Update out of date packages")
        print("  l) List packages & collections      h) Help")
        print("  c) View & Modify Configuration      q) Quit")

    def _show_config(self) -> None:
        print()
        print("Data Server:")
        print(f"  - URL: <{self._ds.url}>")
        print(f"  - {len(self._ds.collections())} Package Collections Available")
        print(f"  - {len(self._ds.packages())} Individual Packages Available")
        print()
        print("Local Machine:")
        print(f"  - Data directory: {self._ds.download_dir}")

    def _simple_interactive_config(self) -> None:
        self._show_config()
        while True:
            print()
            self._simple_interactive_menu("s) Show Config", "u) Set Server URL", "d) Set Data Dir", "m) Main Menu")
            user_input = input("Config> ").strip().lower()
            if user_input == "s":
                self._show_config()
            elif user_input == "d":
                new_dl_dir = input("  New Directory> ").strip()
                if new_dl_dir in ("", "x", "q"):
                    print("  Cancelled!")
                elif os.path.isdir(new_dl_dir):
                    self._ds.download_dir = new_dl_dir
                else:
                    print(f"Directory {new_dl_dir!r} not found!  Create it first.")
            elif user_input == "u":
                new_url = input("  New URL> ").strip()
                if new_url in ("", "x", "q"):
                    print("  Cancelled!")
                else:
                    if not new_url.startswith(("http://", "https://")):
                        new_url = "https://" + new_url
                    try:
                        self._ds.url = new_url
                    except Exception as e:
                        print(f"Error reading <{new_url!r}>:\n  {e}")
            elif user_input == "m":
                break


def unzip(filename: str | Path, root: str | Path, verbose: bool = True) -> None:
    for message in _unzip_iter(filename, root, verbose):
        if isinstance(message, ErrorMessage):
            raise Exception(message)  # noqa: TRY002 - kept for API compatibility


def _unzip_iter(filename: str | Path, root: str | Path, verbose: bool = True):
    """Yield progress messages while extracting ``filename`` into ``root``.

    Modernization: extraction is guarded against zip-slip (members escaping
    the target directory are skipped) — the original wrote members as-is.
    """
    if verbose:
        sys.stdout.write(f"Unzipping {os.path.split(filename)[1]}")
        sys.stdout.flush()

    try:
        zf = zipfile.ZipFile(filename)
    except zipfile.error:
        yield ErrorMessage(None, "Error with downloaded zip file")
        return
    except Exception as e:
        yield ErrorMessage(None, e)
        return

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    root_resolved = root.resolve()
    filelist = [name for name in zf.namelist() if not name.endswith("/")]

    for i, name in enumerate(filelist):
        target = (root / name).resolve()
        if not str(target).startswith(str(root_resolved)):
            logger.warning("Skipping zip member escaping the target dir: %s", name)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(name) as src, open(target, "wb") as outfile:
            outfile.write(src.read())
        if verbose and len(filelist) and (i * 10 / len(filelist) > (i - 1) * 10 / len(filelist)):
            sys.stdout.write(".")
            sys.stdout.flush()
    if verbose:
        print()


downloader = Downloader()


def download_shell() -> None:
    DownloaderShell(downloader).run()


def update() -> None:
    downloader.update()
