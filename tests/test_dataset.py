"""Tests for the dataset-assembly pipeline (gamelogs -> training frame)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from majerus import dataset


def test_build_feature_frame_covers_all_teams(tiny_gamelog_df: pd.DataFrame) -> None:
    """Every team in the gamelogs contributes feature rows, tagged by season."""
    frame = dataset.build_feature_frame(tiny_gamelog_df, season=2024, skip_first_n=2)

    assert set(frame["team_name"].unique()) == {
        "duke",
        "north-carolina",
        "kansas",
        "kentucky",
    }
    assert (frame["season"] == 2024).all()
    assert "team_won" in frame.columns
    assert "off_eff" in frame.columns  # engineered features carried through
    # One row per (team, game date).
    assert not frame.duplicated(subset=["team_name", "Date"]).any()


def test_advanced_columns_flow_into_feature_frame(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """Combined (basic+advanced) gamelogs surface advanced features.

    On the basic-only historical data these columns are dormant; once advanced
    columns are present (the C16 backfill) they must aggregate through to the
    feature frame and count as model features.
    """
    df = tiny_gamelog_df.copy()
    rng = np.random.default_rng(1)
    for col in ("ORtg", "DRtg", "Pace"):
        df[col] = rng.uniform(90.0, 120.0, len(df))

    frame = dataset.build_feature_frame(df, season=2024, skip_first_n=2)

    # Team-side advanced means and their opponent mirrors both appear...
    assert "ORtg" in frame.columns and "opp_ortg" in frame.columns
    assert "DRtg" in frame.columns and "Pace" in frame.columns
    # ...and are picked up as numeric model features.
    assert "ORtg" in dataset.numeric_feature_columns(frame)

    # Contrast: basic-only input leaves the advanced columns absent (not crash).
    basic_frame = dataset.build_feature_frame(
        tiny_gamelog_df, season=2024, skip_first_n=2
    )
    assert "ORtg" not in basic_frame.columns


def test_load_season_gamelogs_handles_mixed_schemas(
    tiny_gamelog_df: pd.DataFrame, tmp_path: Path
) -> None:
    """A mix of basic-only and combined (advanced) CSVs concatenates cleanly.

    Tolerates a partially backfilled cache (some teams re-scraped with advanced
    columns, some not) without dropping rows.
    """
    teams = sorted(tiny_gamelog_df["team"].unique())
    for i, team in enumerate(teams):
        group = tiny_gamelog_df[tiny_gamelog_df["team"] == team].copy()
        if i % 2 == 0:  # half the teams carry advanced columns
            group["ORtg"] = 100.0
        group.to_csv(tmp_path / f"{team}_gamelogs_basic_2023_2024.csv", index=False)

    logs = dataset.load_season_gamelogs(2024, source_dir=tmp_path)

    assert len(logs) == len(tiny_gamelog_df)
    assert "ORtg" in logs.columns  # union of the two schemas
    assert logs["ORtg"].isna().any()  # basic-only teams -> NaN, rows kept


def test_numeric_feature_columns_excludes_target_and_leakage(
    tiny_gamelog_df: pd.DataFrame,
) -> None:
    """Feature columns omit the target, leakage, season tag, and categoricals."""
    frame = dataset.build_feature_frame(tiny_gamelog_df, season=2024, skip_first_n=2)
    cols = dataset.numeric_feature_columns(frame)

    for excluded in (
        "team_won",
        "total_score",
        "season",
        *dataset.CATEGORICAL_FEATURES,
    ):
        assert excluded not in cols
    assert "off_eff" in cols and "opp_off_eff" in cols
    assert len(cols) > 40  # the wide engineered set


def test_time_split_partitions_by_season(tiny_gamelog_df: pd.DataFrame) -> None:
    """time_split yields disjoint train/test partitions by season."""
    f2023 = dataset.build_feature_frame(tiny_gamelog_df, season=2023, skip_first_n=2)
    f2024 = dataset.build_feature_frame(tiny_gamelog_df, season=2024, skip_first_n=2)
    frame = pd.concat([f2023, f2024], ignore_index=True)

    train, test = dataset.time_split(frame, train_seasons=[2023], test_seasons=[2024])

    assert set(train["season"].unique()) == {2023}
    assert set(test["season"].unique()) == {2024}
    assert len(train) + len(test) == len(frame)


def test_save_load_dataset_round_trips(
    tiny_gamelog_df: pd.DataFrame, tmp_cache_dir: Path
) -> None:
    """A dataset persists to parquet under the cache dir and reloads identically."""
    frame = dataset.build_feature_frame(tiny_gamelog_df, season=2024, skip_first_n=2)

    path = dataset.save_dataset(frame, "unit_test")
    assert path.exists()

    loaded = dataset.load_dataset("unit_test")
    pd.testing.assert_frame_equal(loaded, frame)


def _write_season_csvs(gamelogs: pd.DataFrame, season: int, dest: Path) -> None:
    """Write per-team CSVs in the historical data/ naming convention."""
    for team, group in gamelogs.groupby("team"):
        group.to_csv(
            dest / f"{team}_gamelogs_basic_{season - 1}_{season}.csv", index=False
        )


def test_load_season_gamelogs_reads_per_team_csvs(
    tiny_gamelog_df: pd.DataFrame, tmp_path: Path
) -> None:
    """All per-team CSVs for a season concatenate into one gamelog frame."""
    _write_season_csvs(tiny_gamelog_df, 2024, tmp_path)

    logs = dataset.load_season_gamelogs(2024, source_dir=tmp_path)

    assert len(logs) == len(tiny_gamelog_df)
    assert set(logs["team"].unique()) == set(tiny_gamelog_df["team"].unique())


def test_build_training_frame_stacks_seasons(
    tiny_gamelog_df: pd.DataFrame, tmp_path: Path
) -> None:
    """build_training_frame loads each season's CSVs and stacks the features."""
    _write_season_csvs(tiny_gamelog_df, 2023, tmp_path)
    _write_season_csvs(tiny_gamelog_df, 2024, tmp_path)

    frame = dataset.build_training_frame(
        [2023, 2024], source_dir=tmp_path, skip_first_n=2
    )

    assert set(frame["season"].unique()) == {2023, 2024}
    assert "off_eff" in frame.columns and "team_won" in frame.columns


def test_load_conferences_round_trips(tmp_path: Path) -> None:
    """A per-season conference JSON loads into a {team: conf} dict."""
    (tmp_path / "conferences_2024.json").write_text(json.dumps({"duke": "acc"}))
    assert dataset.load_conferences(2024, source_dir=tmp_path) == {"duke": "acc"}


def test_load_conferences_missing_returns_empty(tmp_path: Path) -> None:
    """An absent conference file is not an error -- conf features just stay off."""
    assert dataset.load_conferences(2099, source_dir=tmp_path) == {}


def test_build_training_frame_applies_conference_map(
    tiny_gamelog_df: pd.DataFrame, tmp_path: Path
) -> None:
    """When a conference JSON exists for a season, conf_game flows into the frame."""
    _write_season_csvs(tiny_gamelog_df, 2024, tmp_path)
    (tmp_path / "conferences_2024.json").write_text(
        json.dumps(
            {
                "duke": "acc",
                "north-carolina": "acc",
                "kansas": "big-12",
                "kentucky": "sec",
            }
        )
    )

    frame = dataset.build_training_frame([2024], source_dir=tmp_path, skip_first_n=2)

    assert "conf_game" in frame.columns
    assert "conf_game" in dataset.numeric_feature_columns(frame)
