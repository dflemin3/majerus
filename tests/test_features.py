"""Tests for the game-log feature aggregation pipeline.

These tests are written against the *scraper's actual output schema*
(lowercase metadata, uppercase basic-stat columns, ``opp_*`` opponent
columns, ``Date`` as a datetime column). They pin the schema fix so the
bug where the feature builder referenced capitalised column names that never
existed cannot recur.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from majerus.features import (
    add_per_game_metrics,
    adjusted_ratings,
    build_team_features,
)


def test_add_per_game_metrics_known_values() -> None:
    """KenPom-style per-game metrics match hand-computed values."""
    row = pd.DataFrame(
        {
            "FG": [25.0], "FGA": [60.0], "3P": [8.0], "FTA": [20.0],
            "ORB": [10.0], "TOV": [12.0], "TRB": [33.0],
            "team_points": [70.0], "opponent_points": [65.0],
            "opp_fga": [58.0], "opp_orb": [8.0], "opp_tov": [10.0],
            "opp_fta": [15.0], "opp_trb": [30.0],
        }
    )  # fmt: skip
    out = add_per_game_metrics(row).iloc[0]

    # possessions = FGA - ORB + TOV + 0.44*FTA
    assert out["possessions"] == pytest.approx(70.8)
    assert out["opp_possessions"] == pytest.approx(66.6)
    assert out["off_eff"] == pytest.approx(100 * 70 / 70.8)
    assert out["def_eff"] == pytest.approx(100 * 65 / 66.6)
    assert out["net_eff"] == pytest.approx(100 * 70 / 70.8 - 100 * 65 / 66.6)
    assert out["pace"] == pytest.approx(0.5 * (70.8 + 66.6))
    # four factors
    assert out["efg"] == pytest.approx(29 / 60)
    assert out["tov_pct"] == pytest.approx(12 / 80.8)
    assert out["orb_pct"] == pytest.approx(10 / 32)  # ORB / (ORB + opp_DRB)
    assert out["ft_rate"] == pytest.approx(20 / 60)
    assert out["margin"] == pytest.approx(5.0)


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


def test_build_team_features_includes_derived_team_and_opp_metrics(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """Output carries KenPom-style metrics for both the team and the opponent."""
    result = build_team_features(tiny_gamelog_df, "duke", skip_first_n=2)
    assert result is not None
    for metric in ("off_eff", "def_eff", "net_eff", "efg", "tov_pct", "ft_rate"):
        assert metric in result.columns, f"missing team metric {metric!r}"
        assert f"opp_{metric}" in result.columns, f"missing opp metric opp_{metric!r}"


def test_build_team_features_context_columns_are_sane(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """Form / rest / streak context columns exist and hold plausible values."""
    result = build_team_features(tiny_gamelog_df, "duke", skip_first_n=2)
    assert result is not None
    for col in (
        "rest_days",
        "win_pct",
        "recent_win_pct",
        "win_streak",
        "games_played",
        "opp_win_pct",
    ):
        assert col in result.columns, f"missing context column {col!r}"
    assert (result["win_pct"].between(0.0, 1.0)).all()
    assert (result["recent_win_pct"].between(0.0, 1.0)).all()
    assert (result["rest_days"] >= 0).all()
    assert (result["win_streak"] >= 0).all()
    assert (result["games_played"] >= 2).all()  # skip_first_n warmup


def test_build_team_features_passes_through_advanced_columns(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """When the combined scraper's advanced columns are present, they survive."""
    df = tiny_gamelog_df.copy()
    rng = np.random.default_rng(0)
    df["ORtg"] = rng.uniform(90, 120, size=len(df))
    df["DRtg"] = rng.uniform(90, 120, size=len(df))
    df["Pace"] = rng.uniform(60, 75, size=len(df))

    result = build_team_features(df, "duke", skip_first_n=2)
    assert result is not None
    for col in ("ORtg", "DRtg", "Pace"):
        assert col in result.columns
        assert f"opp_{col.lower()}" in result.columns


def test_build_team_features_omits_advanced_when_absent(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """Basic-only input (e.g. the historical data/ CSVs) yields no advanced cols."""
    result = build_team_features(tiny_gamelog_df, "duke", skip_first_n=2)
    assert result is not None
    assert "ORtg" not in result.columns


def test_build_team_features_matchup_edges_form_and_volatility(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """Explicit matchup edges, form momentum, and volatility are derived from the
    same prior-games aggregates (so they read as a spec, not magic)."""
    result = build_team_features(tiny_gamelog_df, "duke", skip_first_n=2)
    assert result is not None

    for col in (
        "off_def_edge",
        "def_off_edge",
        "net_edge",
        "expected_pace",
        "pace_diff",
        "win_pct_diff",
        "off_eff_momentum",
        "win_pct_momentum",
        "margin_std",
        "off_eff_std",
    ):
        assert col in result.columns, f"missing engineered column {col!r}"

    # Edges/momentum are exact functions of their component columns.
    np.testing.assert_allclose(
        result["off_def_edge"], result["off_eff"] - result["opp_def_eff"]
    )
    np.testing.assert_allclose(
        result["net_edge"], result["net_eff"] - result["opp_net_eff"]
    )
    np.testing.assert_allclose(
        result["win_pct_diff"], result["win_pct"] - result["opp_win_pct"]
    )
    np.testing.assert_allclose(
        result["off_eff_momentum"], result["recent_off_eff"] - result["off_eff"]
    )
    np.testing.assert_allclose(
        result["expected_pace"], 0.5 * (result["pace"] + result["opp_pace"])
    )
    # Volatility (consistency) is non-negative.
    assert (result["margin_std"] >= 0).all()
    assert (result["off_eff_std"] >= 0).all()


def test_build_team_features_venue_and_schedule_density(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """Venue point-diff splits and schedule-density context are emitted and sane."""
    result = build_team_features(tiny_gamelog_df, "duke", skip_first_n=2)
    assert result is not None

    for col in (
        "home_margin",
        "away_margin",
        "games_last_7d",
        "back_to_back",
        "days_since_season_start",
    ):
        assert col in result.columns, f"missing schedule column {col!r}"

    assert set(result["back_to_back"].unique()) <= {0.0, 1.0}
    assert (result["games_last_7d"] >= 0).all()
    assert (result["days_since_season_start"] >= 0).all()


def test_build_team_features_conference_context(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """A supplied conference map adds the team's conference and a conf_game flag."""
    conferences = {
        "duke": "acc",
        "north-carolina": "acc",
        "kansas": "big-12",
        "kentucky": "sec",
    }
    result = build_team_features(
        tiny_gamelog_df, "duke", skip_first_n=2, conferences=conferences
    )
    assert result is not None
    assert (result["conference"] == "acc").all()

    intra = result[result["opponent_name"] == "north-carolina"]
    inter = result[result["opponent_name"] != "north-carolina"]
    assert (intra["conf_game"] == 1).all()
    assert (inter["conf_game"] == 0).all()


def test_build_team_features_without_conf_map_omits_conf_columns(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """No conference map -> no conference columns (graceful, no crash)."""
    result = build_team_features(tiny_gamelog_df, "duke", skip_first_n=2)
    assert result is not None
    assert "conf_game" not in result.columns
    assert "conference" not in result.columns


def test_build_team_features_output_is_finite_and_one_row_per_game(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """Engineered features are finite and there is one row per post-warmup game."""
    result = build_team_features(tiny_gamelog_df, "duke", skip_first_n=2)
    assert result is not None

    numeric = result.select_dtypes("number")
    assert not np.isinf(numeric.to_numpy()).any()
    assert not numeric.isna().to_numpy().any()
    # One feature row per game date.
    assert result["Date"].is_unique
    # Deliberately wide candidate set for downstream selection.
    assert numeric.shape[1] > 40


def test_build_team_features_coerces_string_point_columns(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """Regression: object-dtype point columns must not string-concat total_score.

    The historical data/ CSVs store points as strings (literal "NAN" for
    unplayed games); ``team_points + opponent_points`` on object columns yields
    e.g. "73.051.0" and breaks parquet serialization.
    """
    df = tiny_gamelog_df.copy()
    df["team_points"] = df["team_points"].astype(str)
    df["opponent_points"] = df["opponent_points"].astype(str)

    result = build_team_features(df, "duke", skip_first_n=2)
    assert result is not None
    assert pd.api.types.is_numeric_dtype(result["total_score"])


@pytest.mark.parametrize("team", ["north-carolina", "kansas"])
def test_build_team_features_works_for_multiple_teams(
    tiny_gamelog_df: pd.DataFrame, team: str
) -> None:
    """Same shape contract regardless of which team you ask for."""
    result = build_team_features(tiny_gamelog_df, team, skip_first_n=2)
    assert isinstance(result, pd.DataFrame)
    assert len(result) > 0
    assert (result["team_name"] == team).all()
