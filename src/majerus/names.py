"""Team and conference name normalization.

Standardizes free-form NCAA men's basketball team and conference names to the
``sports-reference.com/cbb`` canonical slug (e.g. ``"north-carolina"``,
``"acc"``).

Lookup tables are shipped as JSON under :mod:`majerus.data` and loaded once at
import time via :mod:`importlib.resources`.
"""

from __future__ import annotations

import json
import unicodedata
from importlib import resources

import numpy as np

__all__ = [
    "all_confs",
    "all_teams",
    "normalize_conf_name",
    "normalize_team_name",
]


def _load_json(name: str) -> dict[str, str]:
    with resources.files("majerus.data").joinpath(name).open("r") as f:
        return json.load(f)


_TEAM_NAMES: dict[str, str] = _load_json("teams.json")
_CONF_NAMES: dict[str, str] = _load_json("confs.json")


def normalize_team_name(
    name: str,
    made_tourney: bool = False,
    return_both: bool = False,
    ignore_errors: bool = False,
) -> str | bool | tuple[str, int]:
    """Normalize an NCAA men's basketball team name.

    Returns the sports-reference canonical slug (e.g. ``"north-carolina"``).
    If the input carries an ``NCAA`` suffix (sports-reference adds this to
    indicate a team that made that season's tournament), the suffix is
    stripped and the flag is propagated via ``made_tourney`` / ``return_both``.

    Args:
        name: Free-form team name, e.g. ``"Duke"``, ``"BYU"``,
            ``"Saint Louis NCAA"``.
        made_tourney: If True, return the made-tournament indicator (1/0)
            instead of the normalized name.
        return_both: If True, return ``(parsed_name, made_tourney_indicator)``.
        ignore_errors: If True, return ``np.nan`` for unknown teams instead
            of raising.

    Returns:
        Normalized slug, the made-tourney flag, or both, depending on flags.

    Raises:
        KeyError: When ``ignore_errors`` is False and the name is unknown.
    """
    parsed_team = unicodedata.normalize("NFKD", str(name)).lower().strip()

    if "st." in parsed_team:
        tmp = parsed_team.split()
        if tmp[0] == "st.":
            parsed_team = parsed_team.replace("st.", "saint")
        elif tmp[-1] == "st.":
            parsed_team = parsed_team.replace("st.", "state")

    for char in ["&", "(", ")", "'", "."]:
        parsed_team = parsed_team.replace(char, "")

    parsed_team = parsed_team.replace("-", " ")
    parts = [el for el in parsed_team.split(" ") if el]
    # "UC X" -> "California X" (many UCs in D1; prefer the canonical form).
    parts = ["california" if wd == "uc" else wd for wd in parts]

    if "ncaa" in parts:
        b_march_madness = 1
        parsed_team = "-".join(parts[:-1])
    else:
        b_march_madness = 0
        parsed_team = "-".join(parts)

    try:
        parsed_team = _TEAM_NAMES[parsed_team]
    except KeyError:
        if ignore_errors:
            parsed_team = np.nan
        else:
            raise KeyError(
                f"Incorrect team name: {parsed_team}. "
                "See this function's docs for valid names."
            ) from None

    if return_both:
        return parsed_team, b_march_madness
    if made_tourney:
        return b_march_madness
    return parsed_team


def normalize_conf_name(name: str, ignore_errors: bool = False) -> str:
    """Normalize an NCAA men's basketball conference name.

    Args:
        name: Free-form conference name, e.g. ``"Atlantic Coast Conference"``
            or ``"acc"``.
        ignore_errors: If True, return ``np.nan`` for unknown conferences
            instead of raising.

    Returns:
        Canonical short conference slug (e.g. ``"acc"``).

    Raises:
        KeyError: When ``ignore_errors`` is False and the conference is
            unknown.
    """
    parsed_conf = unicodedata.normalize("NFKD", name).lower().strip()

    if any(s in parsed_conf for s in ("(east)", "(west)", "(south)", "(north)")):
        parsed_conf = "-".join(parsed_conf.split(" ")[:-1])

    try:
        parsed_conf = _CONF_NAMES[parsed_conf]
    except KeyError:
        if ignore_errors:
            parsed_conf = np.nan
        else:
            raise KeyError(
                f"Incorrect conference name: {parsed_conf}. "
                "See this function's docs for valid names."
            ) from None

    return parsed_conf


def all_teams() -> list[str]:
    """Return a sorted list of unique canonical team slugs."""
    return sorted(set(_TEAM_NAMES.values()))


def all_confs() -> list[str]:
    """Return a sorted list of unique canonical conference slugs."""
    return sorted(set(_CONF_NAMES.values()))
