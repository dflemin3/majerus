#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Functions for standardizing NCAA men's college basketball team and conference
names. Uses the sportsreference CBB naming standard as canonical.

The (team-name, conference-name) lookup tables are shipped as JSON data
files under ``majerus.data`` (``teams.json`` and ``confs.json``) and
loaded once at import time via ``importlib.resources``.

@author: David P. Fleming, 2024
"""

from __future__ import annotations

import json
import unicodedata
from importlib import resources
from typing import Union

import numpy as np

__all__ = ["name_normalizer", "conf_name_normalizer", "get_all_teams", "get_all_confs"]


def _load_json(name: str) -> dict[str, str]:
    with resources.files("majerus.data").joinpath(name).open("r") as f:
        return json.load(f)


__team_names: dict[str, str] = _load_json("teams.json")
__conf_name: dict[str, str] = _load_json("confs.json")


def name_normalizer(
    name: str,
    made_tourney: bool = False,
    return_both: bool = False,
    ignore_errors: bool = False,
) -> Union[str, bool, tuple[str, int]]:
    """Normalize an NCAA men's basketball team name.

    Returns the sportsreference-canonical name (e.g. ``"north-carolina"``).
    If the name carries an ``NCAA`` suffix (sportsreference adds this to
    indicate a team made that season's tournament), the suffix is stripped
    and the flag is propagated via ``made_tourney`` / ``return_both``.

    Parameters
    ----------
    name : str
        Free-form team name, e.g. ``"Duke"``, ``"BYU"``, ``"Saint Louis NCAA"``.
    made_tourney : bool, optional
        If True, return the made-tournament indicator (1/0) instead of the
        normalized name. Defaults to False.
    return_both : bool, optional
        If True, return ``(parsed_name, made_tourney_indicator)``. Defaults
        to False.
    ignore_errors : bool, optional
        If True, return ``np.nan`` for unknown teams instead of raising.
        Defaults to False.

    Returns
    -------
    str | bool | tuple[str, int]
        Normalized name, the made-tourney flag, or both, depending on flags.

    Raises
    ------
    KeyError
        When ``ignore_errors=False`` and the name is not recognized.
    """
    parsed_team = unicodedata.normalize("NFKD", str(name)).lower().strip()

    # Special case: "st." - replace with "saint" or "state" depending on context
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
    # Disambiguate "UC X" - prefer "California X" since there are many UCs in D1.
    parts = ["california" if wd == "uc" else wd for wd in parts]

    if "ncaa" in parts:
        b_march_madness = 1
        parsed_team = "-".join(parts[:-1])
    else:
        b_march_madness = 0
        parsed_team = "-".join(parts)

    try:
        parsed_team = __team_names[parsed_team]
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


def conf_name_normalizer(name: str, ignore_errors: bool = False) -> str:
    """Normalize an NCAA men's basketball conference name.

    Parameters
    ----------
    name : str
        Free-form conference name, e.g. ``"Atlantic Coast Conference"`` or
        ``"acc"``.
    ignore_errors : bool, optional
        If True, return ``np.nan`` for unknown conferences instead of raising.

    Returns
    -------
    str
        The canonical short conference name (e.g. ``"acc"``).

    Raises
    ------
    KeyError
        When ``ignore_errors=False`` and the conference is not recognized.
    """
    parsed_conf = unicodedata.normalize("NFKD", name).lower().strip()

    if any(s in parsed_conf for s in ("(east)", "(west)", "(south)", "(north)")):
        parsed_conf = "-".join(parsed_conf.split(" ")[:-1])

    try:
        parsed_conf = __conf_name[parsed_conf]
    except KeyError:
        if ignore_errors:
            parsed_conf = np.nan
        else:
            raise KeyError(
                f"Incorrect conference name: {parsed_conf}. "
                "See this function's docs for valid names."
            ) from None

    return parsed_conf


def get_all_teams() -> list[str]:
    """Return a sorted list of unique sportsreference-canonical team names."""
    return sorted(set(__team_names.values()))


def get_all_confs() -> list[str]:
    """Return a sorted list of unique sportsreference-canonical conference names."""
    return sorted(set(__conf_name.values()))
