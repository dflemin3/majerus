"""Lightweight logging setup for the CLI.

Library modules call ``logging.getLogger(__name__)`` directly; this file
only exists for the CLI entry-point to opt in to a sensible default
configuration without forcing it on importers.
"""

from __future__ import annotations

import logging


def configure_logging(level: int | str = logging.INFO) -> None:
    """Configure the root logger with a single stream handler.

    Idempotent: re-invocations replace the existing handlers so the CLI
    can call this at every entry point without piling up.
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
    )
    root.addHandler(handler)
    root.setLevel(level)
