"""Collects the live tests only where LIBERO can import: ``import libero.libero`` asks on stdin for the paths its
config file holds when the file is missing."""

import os
from pathlib import Path

_CONFIG = Path(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero")).expanduser() / "config.yaml"
collect_ignore = [] if _CONFIG.exists() else ["test_live_libero.py"]
