"""Smoke test: the package imports and exposes a version."""

import majerus


def test_package_imports() -> None:
    assert hasattr(majerus, "__version__")
    assert isinstance(majerus.__version__, str)
