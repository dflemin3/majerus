#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Season-boundary date constants for NCAA men's college basketball.

Backed by ``majerus.data.seasons.json``. For each season ``YYYY-ZZZZ``
this module exports ``start_reg_YYYYZZZZ``, ``end_reg_YYYYZZZZ``,
``start_tourney_YYYYZZZZ``, ``end_tourney_YYYYZZZZ`` as ``datetime``
objects (or ``None`` for seasons where tournament dates aren't known
yet).

This keeps the existing public API while moving the calendar data into a
versioned JSON file that's diff-friendly when seasons are added or
corrections are made.
"""

from __future__ import annotations

import json
from datetime import datetime
from importlib import resources


def _parse_iso(value: str | None) -> datetime | None:
    if value is None:
        return None
    return datetime.fromisoformat(value)


def _load_seasons() -> dict[str, dict[str, datetime | None]]:
    with resources.files("majerus.data").joinpath("seasons.json").open("r") as f:
        raw = json.load(f)
    return {
        label: {k: _parse_iso(v) for k, v in dates.items()}
        for label, dates in raw.items()
    }


_SEASONS = _load_seasons()


def _export(label: str, dates: dict[str, datetime | None]) -> None:
    """Bind ``start_reg_YYYYZZZZ`` style constants into the module globals."""
    flat = label.replace("-", "")
    for kind in ("start_reg", "end_reg", "start_tourney", "end_tourney"):
        globals()[f"{kind}_{flat}"] = dates.get(kind)


for _label, _dates in _SEASONS.items():
    _export(_label, _dates)
del _label, _dates  # don't pollute the module namespace
