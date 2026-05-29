"""Tests for the dataset-assembly pipeline (gamelogs -> training frame)."""

from __future__ import annotations

from pathlib import Path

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
