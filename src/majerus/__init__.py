"""majerus: machine-learning predictions for college basketball games."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("majerus")
except PackageNotFoundError:  # not installed (e.g. running from source tree)
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
