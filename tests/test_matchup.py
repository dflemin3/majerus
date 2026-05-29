"""Tests for building feature rows for unplayed (hypothetical) matchups."""

from __future__ import annotations

import pandas as pd

from majerus import dataset, features, models


def test_build_matchup_features_returns_one_model_ready_row(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """A matchup row carries the focal team's and opponent's season-to-date form."""
    row = features.build_matchup_features(
        tiny_gamelog_df, "duke", "kansas", team_at_home=True
    )

    assert row is not None
    assert len(row) == 1
    assert row["team_name"].iloc[0] == "duke"
    assert row["opponent_name"].iloc[0] == "kansas"
    assert row["team_at_home"].iloc[0] == 1
    assert row["neutral_site"].iloc[0] == 0
    # engineered features present for both sides
    assert "off_eff" in row.columns and "opp_off_eff" in row.columns


def test_matchup_row_is_scorable_by_a_trained_model(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """A model trained on the feature frame can score the matchup row."""
    frame = dataset.build_feature_frame(tiny_gamelog_df, season=2024, skip_first_n=2)
    model = models.train(frame, estimator="logreg", search=False, calibrate=False)
    cols = dataset.numeric_feature_columns(frame) + dataset.CATEGORICAL_FEATURES

    row = features.build_matchup_features(tiny_gamelog_df, "duke", "kansas")
    p_win = models.predict_win_prob(model, row[cols])

    assert isinstance(p_win, float)
    assert 0.0 <= p_win <= 1.0


def test_build_matchup_features_neutral_site(tiny_gamelog_df: pd.DataFrame) -> None:
    """A neutral-site matchup sets neutral_site and clears team_at_home."""
    row = features.build_matchup_features(
        tiny_gamelog_df, "duke", "kansas", neutral=True
    )
    assert row["neutral_site"].iloc[0] == 1
    assert row["team_at_home"].iloc[0] == 0


def test_build_matchup_features_unknown_team_returns_none(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """A team with no games in the gamelogs yields None (can't form priors)."""
    row = features.build_matchup_features(tiny_gamelog_df, "wofford", "kansas")
    assert row is None
