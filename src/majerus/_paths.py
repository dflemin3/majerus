"""Filesystem layout for cached data and saved models.

Resolution order for any path:
    1. Explicit argument from the caller.
    2. Environment variable (``MAJERUS_DATA_DIR`` / ``MAJERUS_MODELS_DIR``).
    3. Platform-appropriate user cache directory via ``platformdirs``.

The directory is created lazily on first read.
"""

from __future__ import annotations

import os
from pathlib import Path

from platformdirs import user_cache_dir

_APP = "majerus"


def cache_dir() -> Path:
    """Return the root cache directory and ensure it exists."""
    root = Path(user_cache_dir(_APP))
    root.mkdir(parents=True, exist_ok=True)
    return root


def data_dir() -> Path:
    """Return the directory holding raw + processed gamelog data."""
    override = os.environ.get("MAJERUS_DATA_DIR")
    path = Path(override) if override else cache_dir() / "data"
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir() -> Path:
    """Return the directory holding serialised models + their meta sidecars."""
    override = os.environ.get("MAJERUS_MODELS_DIR")
    path = Path(override) if override else cache_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path
