"""Central configuration for data/model locations.

Importing this module has no side effects beyond reading one environment
variable, so it is safe to import from any submodule without cycles.
"""

import os
from pathlib import Path

#: Root directory where goliplot models and corpora are stored.
#: Override with the ``POLYGLOT_DATA_PATH`` environment variable.
#: The 15.10 series used ``goliplot.data_path = "~/"`` (a plain string that
#: the downloader iterated over character by character — a bug); the modern
#: default is a real, writable directory: ``~/goliplot_data``.
data_path: Path = Path(os.environ.get("POLYGLOT_DATA_PATH", str(Path.home() / "goliplot_data"))).expanduser()

__all__ = ["data_path"]
