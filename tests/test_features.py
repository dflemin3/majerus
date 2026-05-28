"""Tests for the game-log feature aggregation pipeline.

These tests are written against the *scraper's actual output schema*
(lowercase metadata, uppercase basic-stat columns, ``opp_*`` opponent
columns, ``Date`` as a datetime column). They pin the schema fix so the
bug where the feature builder referenced capitalised column names that never
existed cannot recur.
"""

from __future__ import annotations

import pandas as pd
import pytest

from majerus.features import build_team_features


def test_build_team_features_returns_dataframe(tiny_gamelog_df: pd.DataFrame) -> None:
    """The function runs end-to-end on a realistic mini-season fixture."""
    result = build_team_features(tiny_gamelog_df, "duke", skip_first_n=2)
    assert isinstance(result, pd.DataFrame)
    assert len(result) > 0


def test_build_team_features_skip_first_n_drops_warmup(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """``skip_first_n`` removes warmup games from the output."""
    n_team_a_games = (tiny_gamelog_df["team"] == "duke").sum()
    result = build_team_features(tiny_gamelog_df, "duke", skip_first_n=2)
    # Output is bounded above by (team's games) - skip_first_n.
    assert len(result) <= n_team_a_games - 2


def test_build_team_features_team_won_is_binary(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """The ``team_won`` target column is 0/1."""
    result = build_team_features(tiny_gamelog_df, "duke", skip_first_n=2)
    assert set(result["team_won"].unique()) <= {0, 1}


def test_build_team_features_attributes_rows_to_requested_team(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """Every output row's ``team_name`` is the team the caller asked for."""
    result = build_team_features(tiny_gamelog_df, "duke", skip_first_n=2)
    assert (result["team_name"] == "duke").all()


def test_build_team_features_returns_none_for_unknown_team(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """A team that played no games yields ``None`` rather than raising."""
    # 'wofford' is in the team-name dict but absent from the fixture.
    result = build_team_features(tiny_gamelog_df, "wofford", skip_first_n=2)
    assert result is None


def test_build_team_features_uses_lowercase_scraper_schema(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """Regression: the function must not assume capitalised column names.

    The scraper emits ``location``/``team``/``opponent``/``team_points``/
    ``opponent_points`` in lowercase. A previous version referenced
    ``Location``/``Team``/``Opponent``/``TeamPoints``/``OpponentPoints``
    and crashed at runtime. This test fails fast (KeyError or NameError)
    if the function regresses.
    """
    # The fixture is lowercase-only - if the function reaches for a
    # capitalised variant we get a KeyError that bubbles out here.
    result = build_team_features(tiny_gamelog_df, "duke", skip_first_n=2)
    assert result is not None


@pytest.mark.parametrize("team", ["north-carolina", "kansas"])
def test_build_team_features_works_for_multiple_teams(
    tiny_gamelog_df: pd.DataFrame, team: str
) -> None:
    """Same shape contract regardless of which team you ask for."""
    result = build_team_features(tiny_gamelog_df, team, skip_first_n=2)
    assert isinstance(result, pd.DataFrame)
    assert len(result) > 0
    assert (result["team_name"] == team).all()
