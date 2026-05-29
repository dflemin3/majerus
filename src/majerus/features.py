"""Per-game feature engineering and aggregation.

Converts a season's gamelogs (one row per played game) into a modelling
dataset where each row is a single game described by the *prior-games*
form of both the focal team and its opponent -- so nothing leaks from the
game being predicted.

Two layers:

* :func:`add_per_game_metrics` derives KenPom-style per-game metrics
  (possessions, offensive/defensive efficiency, four factors, ...) from the
  raw box score.
* :func:`build_team_features` aggregates those plus the raw stats over each
  team's prior games, mirrors them for the opponent, and adds form / rest /
  streak context -- a deliberately wide candidate set for later selection.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import names

logger = logging.getLogger(__name__)


__all__ = [
    "add_per_game_metrics",
    "build_matchup_features",
    "build_team_features",
]


# Raw basic-stat columns the scraper emits for the focal team.
_TEAM_FEATURE_COLS = [
    "FGA",
    "FG%",
    "3PA",
    "3P%",
    "FTA",
    "FT%",
    "ORB",
    "TRB",
    "AST",
    "STL",
    "BLK",
    "TOV",
    "PF",
]

# KenPom-style per-game metrics added by :func:`add_per_game_metrics` and then
# averaged over each team's prior games.
DERIVED_METRICS = [
    "possessions",
    "off_eff",
    "def_eff",
    "net_eff",
    "pace",
    "efg",
    "tov_pct",
    "orb_pct",
    "ft_rate",
    "margin",
]

# Optional advanced columns the combined scraper provides; passed through
# (averaged over prior games) when present in the input frame.
_ADVANCED_COLS = [
    "ORtg",
    "DRtg",
    "Pace",
    "FTr",
    "3PAr",
    "TS%",
    "TRB%",
    "AST%",
    "STL%",
    "BLK%",
    "off_eFG%",
    "off_TOV%",
    "off_ORB%",
    "off_FT/FGA",
    "def_eFG%",
    "def_TOV%",
    "def_ORB%",
    "def_FT/FGA",
]


def add_per_game_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with KenPom-style per-game metrics appended.

    All metrics are derived from the raw box score (Dean Oliver possessions,
    points-per-100 efficiency, the offensive Four Factors), so they work on
    basic-only gamelogs as well as combined basic+advanced ones. Non-finite
    results (e.g. a divide-by-zero on degenerate rows) are coerced to ``NaN``.

    Args:
        df: Gamelogs in the scraper's canonical schema (needs ``FG``, ``FGA``,
            ``3P``, ``FTA``, ``ORB``, ``TOV``, ``team_points``,
            ``opponent_points`` and their ``opp_*`` mirrors).

    Returns:
        A copy of ``df`` with the :data:`DERIVED_METRICS` columns (plus the
        intermediate ``opp_possessions``) added.
    """
    out = df.copy()
    # Box-score columns can arrive as strings (e.g. the historical CSVs use a
    # literal "NAN" for unplayed games, which pandas doesn't read as NA), so
    # coerce everything we compute on to numeric first.
    cols = [
        "FG", "FGA", "3P", "FTA", "ORB", "TOV", "TRB",
        "team_points", "opponent_points",
        "opp_fga", "opp_orb", "opp_tov", "opp_fta", "opp_trb",
    ]  # fmt: skip
    num = {c: pd.to_numeric(df[c], errors="coerce") for c in cols}

    poss = num["FGA"] - num["ORB"] + num["TOV"] + 0.44 * num["FTA"]
    opp_poss = num["opp_fga"] - num["opp_orb"] + num["opp_tov"] + 0.44 * num["opp_fta"]
    opp_drb = num["opp_trb"] - num["opp_orb"]

    out["possessions"] = poss
    out["opp_possessions"] = opp_poss
    out["off_eff"] = 100.0 * num["team_points"] / poss
    out["def_eff"] = 100.0 * num["opponent_points"] / opp_poss
    out["net_eff"] = out["off_eff"] - out["def_eff"]
    out["pace"] = 0.5 * (poss + opp_poss)
    out["efg"] = (num["FG"] + 0.5 * num["3P"]) / num["FGA"]
    out["tov_pct"] = num["TOV"] / (num["FGA"] + 0.44 * num["FTA"] + num["TOV"])
    out["orb_pct"] = num["ORB"] / (num["ORB"] + opp_drb)
    out["ft_rate"] = num["FTA"] / num["FGA"]
    out["margin"] = num["team_points"] - num["opponent_points"]

    return out.replace([np.inf, -np.inf], np.nan)


def _home_name(location: str, team: str, opponent: str) -> str:
    """Identify the home team for a row given the location indicator."""
    if location in ("H", "N"):
        return team
    return opponent


def _trailing_win_streak(won: np.ndarray) -> int:
    """Count consecutive wins at the end of a date-ordered win/loss array."""
    streak = 0
    for w in won[::-1]:
        if w != 1:
            break
        streak += 1
    return streak


def _context_features(
    team_prior: pd.DataFrame, opp_prior: pd.DataFrame, game_date: pd.Timestamp
) -> dict[str, float]:
    """Form / rest / streak context from each side's prior games.

    ``team_prior`` and ``opp_prior`` must be sorted by date ascending.
    """
    won = team_prior["team_won"].to_numpy()
    opp_won = opp_prior["team_won"].to_numpy()
    rest_days = (game_date - team_prior["Date"].max()).days

    return {
        "games_played": float(len(team_prior)),
        "rest_days": float(rest_days),
        "win_pct": float(won.mean()),
        "recent_win_pct": float(won[-5:].mean()),
        "win_streak": float(_trailing_win_streak(won)),
        "recent_off_eff": float(team_prior["off_eff"].tail(5).mean()),
        "recent_def_eff": float(team_prior["def_eff"].tail(5).mean()),
        "opp_win_pct": float(opp_won.mean()),
        "opp_recent_win_pct": float(opp_won[-5:].mean()),
    }


def _mean_cols(df: pd.DataFrame) -> list[str]:
    """Columns averaged over a team's prior games (advanced cols if present)."""
    cols = list(_TEAM_FEATURE_COLS) + DERIVED_METRICS
    return cols + [col for col in _ADVANCED_COLS if col in df.columns]


def _venue_schedule_features(
    team_prior: pd.DataFrame, game_date: pd.Timestamp
) -> dict[str, float]:
    """Venue point-diff splits and schedule-density context from prior games.

    Home/away margin splits fall back to the overall prior-games margin when a
    team has no prior game at that venue yet, so the columns stay finite.
    """
    margin = team_prior["margin"]
    location = team_prior["location"]
    overall = float(margin.mean())
    home = margin[location == "H"]
    away = margin[location == "A"]

    rest_days = (game_date - team_prior["Date"].max()).days
    last_week = team_prior["Date"] > (game_date - pd.Timedelta(days=7))

    return {
        "home_margin": float(home.mean()) if len(home) else overall,
        "away_margin": float(away.mean()) if len(away) else overall,
        "games_last_7d": float(last_week.sum()),
        "back_to_back": float(rest_days <= 1),
        "days_since_season_start": float((game_date - team_prior["Date"].min()).days),
    }


def _matchup_edges(
    team_means: pd.Series,
    opp_means: pd.Series,
    context: dict[str, float],
    team_prior: pd.DataFrame,
) -> dict[str, float]:
    """Explicit matchup edges, form momentum, and volatility (consistency).

    All quantities are functions of the prior-games aggregates already computed
    for the row, so they add no new leakage. The set is deliberately collinear
    with its inputs -- feature selection (downstream) prunes the redundancy.
    """
    return {
        # Matchup edges: pre-compute the deltas a linear model would otherwise
        # have to learn from the separate team / opp columns.
        "off_def_edge": team_means["off_eff"] - opp_means["def_eff"],
        "def_off_edge": opp_means["off_eff"] - team_means["def_eff"],
        "net_edge": team_means["net_eff"] - opp_means["net_eff"],
        "expected_pace": 0.5 * (team_means["pace"] + opp_means["pace"]),
        "pace_diff": team_means["pace"] - opp_means["pace"],
        "win_pct_diff": context["win_pct"] - context["opp_win_pct"],
        # Form trend: recent (last-5) form relative to the season-to-date mean.
        "off_eff_momentum": context["recent_off_eff"] - team_means["off_eff"],
        "win_pct_momentum": context["recent_win_pct"] - context["win_pct"],
        # Volatility: how consistent the team has been (population std).
        "margin_std": float(team_prior["margin"].std(ddof=0)),
        "off_eff_std": float(team_prior["off_eff"].std(ddof=0)),
    }


def _aggregate_features(
    team_prior: pd.DataFrame,
    opp_prior: pd.DataFrame,
    mean_cols: list[str],
    game_date: pd.Timestamp,
) -> dict[str, float]:
    """Aggregate one feature row from a team's and opponent's prior games.

    Both ``team_prior`` and ``opp_prior`` must be sorted by date ascending.
    Produces the team means, the ``opp_*`` opponent means, form context, and
    matchup edges -- shared by per-game (:func:`build_team_features`) and matchup
    (:func:`build_matchup_features`) construction.
    """
    team_means = team_prior[mean_cols].astype(float).mean()
    opp_means = opp_prior[mean_cols].astype(float).mean()

    row = {col: team_means[col] for col in mean_cols}
    row.update({f"opp_{col.lower()}": opp_means[col] for col in mean_cols})
    context = _context_features(team_prior, opp_prior, game_date)
    row.update(context)
    row.update(_matchup_edges(team_means, opp_means, context, team_prior))
    row.update(_venue_schedule_features(team_prior, game_date))
    return row


def _conference_features(
    conferences: dict[str, str] | None, team: str, opponent: str
) -> dict[str, str | int | None]:
    """The team's conference plus a same-conference flag vs ``opponent``.

    Conference membership is fixed for a season and known before tip-off, so
    these are leakage-free. Returns an empty dict when no map is supplied.
    """
    if conferences is None:
        return {}
    team_conf = conferences.get(team)
    return {
        "conference": team_conf,
        "conf_game": int(
            team_conf is not None and conferences.get(opponent) == team_conf
        ),
    }


def build_team_features(
    df: pd.DataFrame | str,
    team: str,
    skip_first_n: int = 10,
    verbose: bool = False,
    conferences: dict[str, str] | None = None,
) -> pd.DataFrame | None:
    """Aggregate per-team gamelogs into one row per game.

    For each game played by ``team`` after ``skip_first_n`` warmup games,
    aggregate the team's prior-games stats and the opponent's prior-games
    stats into a single feature row. Output schema is independent of which
    team you ask for.

    Args:
        df: Full-season gamelogs (a DataFrame) or path to a CSV thereof.
            Expected columns match the scraper's lowercase metadata schema:
            ``Date``, ``team``, ``opponent``, ``location`` (``H``/``A``/``N``),
            ``team_points``, ``opponent_points``, ``team_won``, plus basic
            stat columns (``FGA``, ``FG%``, ...) and their ``opp_*`` mirrors.
        team: Team to extract features for. Normalized via
            :func:`names.normalize_team_name`.
        skip_first_n: Number of warmup games per team to ignore before
            emitting rows.
        verbose: Emit per-team debug logs.
        conferences: Optional ``{team: conference}`` map. When given, each row
            gets the team's ``conference`` and a ``conf_game`` flag (1 if the
            opponent shares the team's conference). Omitted when not supplied.

    Returns:
        One row per post-warmup game with aggregated team and opponent stats
        plus metadata columns, or ``None`` if the team played no games in
        ``df`` (e.g. did not play D1 that season).
    """
    if isinstance(df, str):
        df = pd.read_csv(df)

    parsed_team = names.normalize_team_name(
        team, made_tourney=False, return_both=False, ignore_errors=False
    )

    df = df.copy()
    # Points may arrive as strings (historical CSVs use literal "NAN"); coerce
    # before arithmetic so total_score is numeric, not string-concatenated.
    df["team_points"] = pd.to_numeric(df["team_points"], errors="coerce")
    df["opponent_points"] = pd.to_numeric(df["opponent_points"], errors="coerce")
    df["home_name"] = df.apply(
        lambda x: _home_name(x["location"], x["team"], x["opponent"]), axis=1
    )
    df["team_at_home"] = pd.Series(df["location"] == "H", index=df.index, dtype=int)
    df["neutral_site"] = pd.Series(df["location"] == "N", index=df.index, dtype=int)
    df["total_score"] = df["team_points"] + df["opponent_points"]
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")

    # Derive KenPom-style per-game metrics for every team's games up front so
    # both the focal team and its opponents can be aggregated from them.
    df = add_per_game_metrics(df)

    mean_cols = _mean_cols(df)

    if verbose:
        logger.debug("processing gamelogs for %s", parsed_team)

    team_df = df[df["team"] == parsed_team].copy()
    if team_df.empty:
        logger.info("no data for %s", parsed_team)
        return None
    team_df = team_df.sort_values("Date").reset_index(drop=True)

    rows = []
    for ii in range(skip_first_n, len(team_df)):
        game = team_df.iloc[ii]
        opp = game["opponent"]
        game_date = game["Date"]

        team_prior = team_df[team_df["Date"] < game_date]
        opp_full = df[df["team"] == opp]
        opp_prior = opp_full[opp_full["Date"] < game_date].sort_values("Date")

        if team_prior.empty or opp_prior.empty:
            continue

        row = _aggregate_features(team_prior, opp_prior, mean_cols, game_date)
        row.update(
            {
                "team_name": parsed_team,
                "opponent_name": opp,
                "team_at_home": game["team_at_home"],
                "neutral_site": game["neutral_site"],
                "team_won": game["team_won"],
                "total_score": game["total_score"],
                "Date": game_date,
                "location": game["location"],
                "home_name": game["home_name"],
            }
        )
        row.update(_conference_features(conferences, parsed_team, opp))
        rows.append(row)

    return pd.DataFrame.from_records(rows)


def build_matchup_features(
    gamelogs: pd.DataFrame | str,
    team: str,
    opponent: str,
    team_at_home: bool = True,
    neutral: bool = False,
    as_of: str | pd.Timestamp | None = None,
    conferences: dict[str, str] | None = None,
) -> pd.DataFrame | None:
    """Build one model-ready feature row for an *unplayed* matchup.

    Aggregates each side's season-to-date form (their games strictly before
    ``as_of``) into a single row matching :func:`build_team_features`'s feature
    schema, so a trained model can predict ``P(team beats opponent)``. Unlike
    :func:`build_team_features`, no box score for the game is required -- this is
    the inference path for games that haven't happened yet.

    Args:
        gamelogs: All teams' played games (a DataFrame or CSV path), scraper
            schema.
        team: Focal team (the one whose win probability is predicted).
        opponent: Opposing team.
        team_at_home: Whether ``team`` is the home side (ignored if ``neutral``).
        neutral: Whether the game is at a neutral site.
        as_of: Only games strictly before this date inform the features;
            defaults to the day after the latest game in ``gamelogs``.
        conferences: Optional ``{team: conference}`` map (see
            :func:`build_team_features`); adds ``conference`` / ``conf_game``.

    Returns:
        A one-row DataFrame, or ``None`` if either side has no prior games.
    """
    if isinstance(gamelogs, str):
        gamelogs = pd.read_csv(gamelogs)

    df = gamelogs.copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
    df = add_per_game_metrics(df)

    focal = names.normalize_team_name(team)
    opp = names.normalize_team_name(opponent)
    cutoff = (
        pd.Timestamp(as_of)
        if as_of is not None
        else df["Date"].max() + pd.Timedelta(days=1)
    )

    team_prior = df[(df["team"] == focal) & (df["Date"] < cutoff)].sort_values("Date")
    opp_prior = df[(df["team"] == opp) & (df["Date"] < cutoff)].sort_values("Date")
    if team_prior.empty or opp_prior.empty:
        logger.info("insufficient prior games for %s vs %s", focal, opp)
        return None

    row = _aggregate_features(team_prior, opp_prior, _mean_cols(df), cutoff)
    row.update(
        {
            "team_name": focal,
            "opponent_name": opp,
            "team_at_home": 0 if neutral else int(team_at_home),
            "neutral_site": int(neutral),
            **_conference_features(conferences, focal, opp),
        }
    )
    return pd.DataFrame([row])
