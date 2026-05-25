#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Functions and utilities for taking a complete list of a season's gamelogs and
converting it into a dataset where each row corresponds to 1 game. Each row
contains aggregated statistics for each team (denoted team and opponent) and
response variables that indicate the result of the game, e.g. whether or not team
won the game and what the total score was.

@author: David P. Fleming, 2024
"""

import logging
from typing import Union

import pandas as pd

from . import parser

logger = logging.getLogger(__name__)


__all__ = ["process_game_logs"]


# Basic-stat columns the scraper emits for the focal team.
_TEAM_FEATURE_COLS = [
    "FGA", "FG%", "3PA", "3P%", "FTA", "FT%",
    "ORB", "TRB", "AST", "STL", "BLK", "TOV", "PF",
]

# Opponent-side mirror columns the scraper emits.
_OPP_FEATURE_COLS = [
    "opp_fga", "opp_fg%", "opp_3pa", "opp_3p%", "opp_fta", "opp_ft%",
    "opp_orb", "opp_trb", "opp_ast", "opp_stl", "opp_blk", "opp_tov", "opp_pf",
]


def __home_name(location: str, team: str, opponent: str) -> str:
    """Identify the home team given a per-row location indicator.

    Parameters
    ----------
    location : str
        Home (``H``), Away (``A``), or Neutral (``N``).
    team : str
        Focal team name.
    opponent : str
        Opponent name.

    Returns
    -------
    str
        Name of the home team.
    """
    if location in ("H", "N"):
        return team
    return opponent


def process_game_logs(
    df: Union[pd.DataFrame, str],
    team: str,
    skip_first_n: int = 10,
    verbose: bool = False,
) -> Union[pd.DataFrame, None]:
    """Aggregate per-team gamelogs into one row per game.

    For each game played by ``team`` after ``skip_first_n`` warmup games,
    aggregate the team's prior-games stats and the opponent's prior-games
    stats into a single feature row. Output is the same schema regardless
    of which team you ask for.

    Parameters
    ----------
    df : pandas.DataFrame or str
        Full-season gamelogs (as a DataFrame) or a path to a CSV thereof.
        Expected columns match the scraper's lowercase metadata schema:
        ``Date``, ``team``, ``opponent``, ``location`` (one of ``H``/``A``/
        ``N``), ``team_points``, ``opponent_points``, ``team_won``, plus
        the basic stat columns (``FGA``, ``FG%``, ...) and their ``opp_*``
        opponent mirrors.
    team : str
        Team to extract features for (will be normalized via
        :func:`majerus.parser.name_normalizer`).
    skip_first_n : int, optional
        Number of warmup games per team to ignore before emitting rows.
        Defaults to 10.
    verbose : bool, optional
        Emit per-team debug logs. Defaults to False.

    Returns
    -------
    pandas.DataFrame or None
        One row per post-warmup game with aggregated team and opponent
        stats plus metadata columns. ``None`` if the team played no games
        in the provided ``df`` (e.g. did not play D1 that season).
    """
    if isinstance(df, str):
        df = pd.read_csv(df)

    parsed_team = parser.name_normalizer(
        team, made_tourney=False, return_both=False, ignore_errors=False
    )

    df = df.copy()
    df["home_name"] = df.apply(
        lambda x: __home_name(x["location"], x["team"], x["opponent"]), axis=1
    )
    df["team_at_home"] = pd.Series(
        df["location"] == "H", index=df.index, dtype=int
    )
    df["neutral_site"] = pd.Series(
        df["location"] == "N", index=df.index, dtype=int
    )
    df["total_score"] = df["team_points"] + df["opponent_points"]
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")

    final_cols = list(_TEAM_FEATURE_COLS) + list(_OPP_FEATURE_COLS) + [
        "team_name",
        "opponent_name",
        "team_at_home",
        "neutral_site",
        "team_won",
        "total_score",
        "Date",
        "location",
        "home_name",
    ]

    if verbose:
        logger.debug("processing gamelogs for %s", parsed_team)

    team_df = df[df["team"] == parsed_team].copy()
    if team_df.empty:
        logger.info("no data for %s", parsed_team)
        return None
    team_df = team_df.sort_values("Date").reset_index(drop=True)

    games = []
    for ii in range(skip_first_n, len(team_df)):
        opp = team_df.iloc[ii]["opponent"]
        game_date = team_df.iloc[ii]["Date"]

        team_prior = team_df[team_df["Date"] < game_date]
        opp_full = df[df["team"] == opp]
        opp_prior = opp_full[opp_full["Date"] < game_date]

        if team_prior.empty or opp_prior.empty:
            continue

        team_stats = team_prior[_TEAM_FEATURE_COLS].astype(float).mean()
        opp_stats = opp_prior[_TEAM_FEATURE_COLS].astype(float).mean()
        # Opponent's prior stats live in the focal-team columns from
        # opp's perspective; rename to opp_* for the output row.
        opp_stats.index = _OPP_FEATURE_COLS

        row = list(team_stats.values) + list(opp_stats.values)
        row.append(parsed_team)
        row.append(opp)
        row.append(team_df.iloc[ii]["team_at_home"])
        row.append(team_df.iloc[ii]["neutral_site"])
        row.append(team_df.iloc[ii]["team_won"])
        row.append(team_df.iloc[ii]["total_score"])
        row.append(game_date)
        row.append(team_df.iloc[ii]["location"])
        row.append(team_df.iloc[ii]["home_name"])
        games.append(row)

    return pd.DataFrame.from_records(games, columns=final_cols)
