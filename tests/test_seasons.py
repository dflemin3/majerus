"""Tests for season date constants.

Regression-pins the calendar-year sanity of every season-boundary date
in ``majerus.utils``. A previous version of the file had the years
2021/2022 hard-coded for the 2022-23 and 2023-24 season constants;
this test fails fast on that kind of off-by-a-year typo.
"""

from __future__ import annotations

import re
from datetime import datetime

import pytest

from majerus import utils

SEASON_RE = re.compile(r"^(start|end)_(reg|tourney)_(\d{4})(\d{4})$")


def _all_season_dates() -> list[tuple[str, str, str, int, int, datetime | None]]:
    """Yield (attr_name, kind, phase, start_year, end_year, value) tuples."""
    out = []
    for name in dir(utils):
        m = SEASON_RE.match(name)
        if not m:
            continue
        kind, phase, y1, y2 = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        out.append((name, kind, phase, y1, y2, getattr(utils, name)))
    return out


def test_season_constants_exist() -> None:
    """We discover season boundary constants for at least 2010-11 through 2023-24."""
    found = {(y1, y2) for _, _, _, y1, y2, _ in _all_season_dates()}
    expected_seasons = {(y, y + 1) for y in range(2010, 2024)}
    assert expected_seasons.issubset(found), found


@pytest.mark.parametrize(
    "name, kind, phase, year1, year2, value", _all_season_dates()
)
def test_season_date_calendar_year_matches_label(
    name: str,
    kind: str,
    phase: str,
    year1: int,
    year2: int,
    value: datetime | None,
) -> None:
    """The calendar year of each boundary date must match its season label.

    ``start_reg_YYYY_ZZZZ`` falls in calendar year YYYY (Nov of YYYY).
    Every other boundary (``end_reg``, ``start_tourney``, ``end_tourney``)
    falls in calendar year ZZZZ (Mar-Apr of ZZZZ).
    """
    if value is None:
        pytest.skip(f"{name} is None (season not yet known)")
    expected_year = year1 if (kind == "start" and phase == "reg") else year2
    assert value.year == expected_year, (
        f"{name} = {value.isoformat()} but should be in calendar year "
        f"{expected_year}"
    )


def test_regular_season_is_chronological() -> None:
    """For every season, ``end_reg >= start_reg`` and ``start_tourney`` (if
    present) follows ``end_reg``."""
    by_season: dict[tuple[int, int], dict[str, datetime | None]] = {}
    for name, kind, phase, y1, y2, value in _all_season_dates():
        by_season.setdefault((y1, y2), {})[f"{kind}_{phase}"] = value
    for (y1, y2), parts in by_season.items():
        sr, er = parts.get("start_reg"), parts.get("end_reg")
        assert sr is not None and er is not None, f"missing reg for {y1}-{y2}"
        assert er >= sr, f"{y1}-{y2}: end_reg {er} < start_reg {sr}"
        st = parts.get("start_tourney")
        if st is not None:
            assert st > er, f"{y1}-{y2}: start_tourney {st} <= end_reg {er}"
            et = parts.get("end_tourney")
            if et is not None:
                assert et >= st, f"{y1}-{y2}: end_tourney {et} < start_tourney {st}"
