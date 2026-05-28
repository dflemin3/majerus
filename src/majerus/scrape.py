"""Scrapers for sports-reference.com/cbb men's basketball gamelogs.

Downloads, parses, and restructures basic and advanced per-game team logs
into ``pandas.DataFrame``s with the canonical lowercase column schema used
across the rest of the package.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import requests

from . import names

logger = logging.getLogger(__name__)


__all__ = [
    "scrape_team_advanced",
    "scrape_team_basic",
    "scrape_team_combined",
]


def scrape_team_basic(
    team: str,
    season: int,
    verbose: bool = False,
    normalize_names: bool = True,
    headers: dict | None = None,
    proxies: dict | None = None,
) -> pd.DataFrame | None:
    """Scrape basic gamelogs for ``team`` in the season ending in ``season``.

    Hits ``https://www.sports-reference.com/cbb/schools/<team>/<season>-gamelogs.html``.

    Args:
        team: Team name (free-form; normalized via :func:`names.normalize_team_name`).
        season: Year the season *ends* in. For the 2014-15 season pass ``2015``.
        verbose: Emit per-scrape info logs.
        normalize_names: Normalize team / opponent names to canonical slugs.
        headers: Optional headers dict forwarded to ``requests.get``.
        proxies: Optional proxies dict forwarded to ``requests.get``.

    Returns:
        DataFrame with one row per game in canonical lowercase schema, or
        ``None`` if the request failed.
    """
    if season > 2024:
        raise OSError("ERROR: Can't scrape data from the future!")
    if season < 2011:
        raise OSError("ERROR: Haven't validated scraping for seasons < 2010-2011!")

    parsed_team = names.normalize_team_name(team, ignore_errors=False)

    if verbose:
        logger.info(
            "scraping basic gamelogs for %s for the %d-%d season",
            parsed_team,
            season - 1,
            season,
        )

    url = f"https://www.sports-reference.com/cbb/schools/{parsed_team}/{season}-gamelogs.html"

    try:
        r = requests.get(url, proxies=proxies, headers=headers)
        if r.status_code < 400:
            df = pd.read_html(
                r.content,
                parse_dates=True,
                attrs={"id": "sgl-basic_NCAAM"},
                header=1,
                index_col=1,
            )[0]
        else:
            logger.warning("request failed with status code %d", r.status_code)
            return None
    except requests.RequestException as exc:
        logger.warning("request failed with exception: %s", exc)
        return None

    df = df[df.index.notnull()].copy()
    df = df[df.index != "Date"].copy()
    df.index = pd.to_datetime(df.index, format="%Y-%m-%d")

    df.drop(columns=["Unnamed: 23", "G"], inplace=True)
    df["location"] = df["Unnamed: 2"].copy()
    df.drop(columns=["Unnamed: 2"], inplace=True)

    df["location"] = df["location"].fillna("H")
    df["location"] = df["location"].apply(lambda x: "A" if x == "@" else x)

    if normalize_names:
        df["team"] = pd.Series([parsed_team for _ in range(len(df))], index=df.index)
        df["Opp"] = df["Opp"].apply(names.normalize_team_name, ignore_errors=True)
    else:
        df["team"] = pd.Series([team for _ in range(len(df))], index=df.index)
    df.dropna(subset=["Opp"], axis=0, inplace=True)

    df["team_won"] = df["W/L"].copy()
    df.drop(columns=["W/L"], axis=0, inplace=True)

    dtypes = {
        "Opp": str,
        "team_won": str,
        "Tm": np.float64,
        "Opp.1": np.float64,
        "FG": np.float64,
        "FGA": np.float64,
        "FG%": np.float64,
        "3P": np.float64,
        "3PA": np.float64,
        "3P%": np.float64,
        "FT": np.float64,
        "FTA": np.float64,
        "FT%": np.float64,
        "ORB": np.float64,
        "TRB": np.float64,
        "AST": np.float64,
        "STL": np.float64,
        "BLK": np.float64,
        "TOV": np.float64,
        "PF": np.float64,
        "FG.1": np.float64,
        "FGA.1": np.float64,
        "FG%.1": np.float64,
        "3P.1": np.float64,
        "3PA.1": np.float64,
        "3P%.1": np.float64,
        "FT.1": np.float64,
        "FTA.1": np.float64,
        "FT%.1": np.float64,
        "ORB.1": np.float64,
        "TRB.1": np.float64,
        "AST.1": np.float64,
        "STL.1": np.float64,
        "BLK.1": np.float64,
        "TOV.1": np.float64,
        "PF.1": np.float64,
        "location": str,
        "team": str,
    }
    df = df.astype(dtypes)

    df["team_won"] = df["team_won"].apply(lambda x: str(x).split()[0])
    df["team_won"] = df["team_won"].apply(lambda x: 1 if x == "W" else 0)

    col_map = {
        "Opp": "opponent",
        "Tm": "team_points",
        "Opp.1": "opponent_points",
        "FG.1": "opp_fg",
        "FGA.1": "opp_fga",
        "FG%.1": "opp_fg%",
        "3P.1": "opp_3p",
        "3PA.1": "opp_3pa",
        "3P%.1": "opp_3p%",
        "FT.1": "opp_ft",
        "FTA.1": "opp_fta",
        "FT%.1": "opp_ft%",
        "ORB.1": "opp_orb",
        "TRB.1": "opp_trb",
        "AST.1": "opp_ast",
        "STL.1": "opp_stl",
        "BLK.1": "opp_blk",
        "TOV.1": "opp_tov",
        "PF.1": "opp_pf",
    }
    df.rename(columns=col_map, inplace=True)

    return df


def scrape_team_advanced(
    team: str,
    season: int,
    verbose: bool = False,
    normalize_names: bool = True,
    headers: dict | None = None,
    proxies: dict | None = None,
) -> pd.DataFrame | None:
    """Scrape advanced gamelogs for ``team`` in the season ending in ``season``.

    Hits ``https://www.sports-reference.com/cbb/schools/<team>/<season>-gamelogs-advanced.html``.

    Args:
        team: Team name (free-form; normalized via :func:`names.normalize_team_name`).
        season: Year the season *ends* in. For the 2014-15 season pass ``2015``.
        verbose: Emit per-scrape info logs.
        normalize_names: Normalize team / opponent names to canonical slugs.
        headers: Optional headers dict forwarded to ``requests.get``.
        proxies: Optional proxies dict forwarded to ``requests.get``.

    Returns:
        DataFrame with one row per game in canonical lowercase schema, or
        ``None`` if the request failed.
    """
    if season > 2024:
        raise OSError("ERROR: Can't scrape data from the future!")
    if season < 2011:
        raise OSError("ERROR: Haven't validated scraping for seasons < 2010-2011!")

    parsed_team = names.normalize_team_name(team, ignore_errors=False)

    if verbose:
        logger.info(
            "scraping advanced gamelogs for %s for the %d-%d season",
            parsed_team,
            season - 1,
            season,
        )

    url = f"https://www.sports-reference.com/cbb/schools/{parsed_team}/{season}-gamelogs-advanced.html"

    try:
        r = requests.get(url, proxies=proxies, headers=headers)
        if r.status_code < 400:
            df = pd.read_html(
                r.content,
                parse_dates=True,
                attrs={"id": "sgl-advanced"},
                header=1,
                index_col=1,
            )[0]
        else:
            logger.warning("request failed with status code %d", r.status_code)
            return None
    except requests.RequestException as exc:
        logger.warning("request failed with exception: %s", exc)
        return None

    df = df[df.index.notnull()].copy()
    df = df[df.index != "Date"].copy()
    df.index = pd.to_datetime(df.index, format="%Y-%m-%d")

    df.drop(columns=["Unnamed: 17", "Unnamed: 22", "G"], inplace=True)
    df["location"] = df["Unnamed: 2"].copy()
    df.drop(columns=["Unnamed: 2"], inplace=True)

    df["location"] = df["location"].fillna("H")
    df["location"] = df["location"].apply(lambda x: "A" if x == "@" else x)

    if normalize_names:
        df["team"] = pd.Series([parsed_team for _ in range(len(df))], index=df.index)
        df["Opp"] = df["Opp"].apply(names.normalize_team_name, ignore_errors=True)
    else:
        df["team"] = pd.Series([team for _ in range(len(df))], index=df.index)
    df.dropna(subset=["Opp"], axis=0, inplace=True)

    df["team_won"] = df["W/L"].copy()
    df.drop(columns=["W/L"], axis=0, inplace=True)

    dtypes = {
        "Opp": str,
        "Tm": np.float64,
        "Opp.1": np.float64,
        "ORtg": np.float64,
        "DRtg": np.float64,
        "Pace": np.float64,
        "FTr": np.float64,
        "3PAr": np.float64,
        "TS%": np.float64,
        "TRB%": np.float64,
        "AST%": np.float64,
        "STL%": np.float64,
        "BLK%": np.float64,
        "eFG%": np.float64,
        "TOV%": np.float64,
        "ORB%": np.float64,
        "FT/FGA": np.float64,
        "eFG%.1": np.float64,
        "TOV%.1": np.float64,
        "DRB%": np.float64,
        "FT/FGA.1": np.float64,
        "location": str,
        "team": str,
        "team_won": str,
    }
    df = df.astype(dtypes)

    df["team_won"] = df["team_won"].apply(lambda x: str(x).split()[0])
    df["team_won"] = df["team_won"].apply(lambda x: 1 if x == "W" else 0)

    col_map = {
        "Opp": "opponent",
        "Tm": "team_points",
        "Opp.1": "opponent_points",
        "eFG%.1": "opponent_efg%",
        "TOV%.1": "opponent_tov%",
        "FT/FGA.1": "opponent_ft_per_fga",
    }
    df.rename(columns=col_map, inplace=True)

    return df


def scrape_team_combined(
    team: str,
    season: int,
    verbose: bool = False,
    normalize_names: bool = True,
    headers: dict | None = None,
    proxies: dict | None = None,
) -> pd.DataFrame:
    """Scrape and merge basic + advanced gamelogs for ``team`` in ``season``.

    Args:
        team: Team name (free-form; normalized via :func:`names.normalize_team_name`).
        season: Year the season *ends* in. For the 2014-15 season pass ``2015``.
        verbose: Emit per-scrape info logs.
        normalize_names: Normalize team / opponent names to canonical slugs.
        headers: Optional headers dict forwarded to ``requests.get``.
        proxies: Optional proxies dict forwarded to ``requests.get``.

    Returns:
        DataFrame joining basic and advanced gamelogs; advanced columns
        already present in basic output are discarded.
    """
    df_basic = scrape_team_basic(
        team,
        season,
        verbose=verbose,
        normalize_names=normalize_names,
        headers=headers,
        proxies=proxies,
    )
    df_adv = scrape_team_advanced(
        team,
        season,
        verbose=verbose,
        normalize_names=normalize_names,
        headers=headers,
        proxies=proxies,
    )

    df = df_basic.join(df_adv, how="left", rsuffix="_dup")
    drop_cols = [x for x in df if x.endswith("_dup")]
    df.drop(drop_cols, axis=1, inplace=True)
    return df
