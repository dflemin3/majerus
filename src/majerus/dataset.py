"""Assemble modelling datasets from gamelogs.

Turns raw gamelogs (one row per played game, all teams in one frame) into a
training frame where each row is a single team-game described by leakage-free
prior-games features, then stacks seasons, persists to parquet, and provides a
season-based train/test split.

Column groups (:data:`TARGET`, :data:`CATEGORICAL_FEATURES`,
:func:`numeric_feature_columns`) are exported for the modelling layer so the
two stay in sync.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from . import features
from ._paths import data_dir

logger = logging.getLogger(__name__)

__all__ = [
    "CATEGORICAL_FEATURES",
    "TARGET",
    "build_feature_frame",
    "build_training_frame",
    "load_conferences",
    "load_dataset",
    "load_season_gamelogs",
    "numeric_feature_columns",
    "save_dataset",
    "time_split",
]

# Binary classification target: did the focal team win?
TARGET = "team_won"

# Binary game-context features (one-hot encoded downstream, not scaled).
CATEGORICAL_FEATURES = ["team_at_home", "neutral_site"]

# Columns that are metadata or outcomes, never model inputs. ``total_score`` is
# the actual combined score of the game being predicted -- a leak if used as a
# feature -- so it is excluded here (it may serve as a regression target later).
_NON_FEATURE_COLS = {
    TARGET,
    "total_score",
    "season",
    "team_name",
    "opponent_name",
    "home_name",
    "location",
    "Date",
}


def numeric_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return the numeric feature columns of a training frame.

    Everything numeric except the target, leakage/metadata columns, and the
    categorical context features (handled separately by the model pipeline).
    """
    excluded = _NON_FEATURE_COLS | set(CATEGORICAL_FEATURES)
    return [col for col in frame.select_dtypes("number").columns if col not in excluded]


def build_feature_frame(
    gamelogs: pd.DataFrame,
    season: int | None = None,
    teams: list[str] | None = None,
    skip_first_n: int = 10,
    conferences: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Build a per-team-game feature frame from a season's gamelogs.

    Runs :func:`features.build_team_features` for every team present (or the
    given ``teams``) and concatenates the results.

    Args:
        gamelogs: All teams' games for a season in the scraper's schema.
        season: Tagged onto each row as a ``season`` column when provided.
        teams: Restrict to these teams; defaults to every team in ``gamelogs``.
        skip_first_n: Warmup games skipped per team.
        conferences: Optional ``{team: conference}`` map passed to
            :func:`features.build_team_features` (adds ``conference`` /
            ``conf_game``).

    Returns:
        One row per (team, game) with engineered features, the target, and
        metadata. Empty frame if no team produced rows.
    """
    if teams is None:
        teams = sorted(gamelogs["team"].dropna().unique())

    frames = []
    for team in teams:
        team_frame = features.build_team_features(
            gamelogs, team, skip_first_n=skip_first_n, conferences=conferences
        )
        if team_frame is not None and not team_frame.empty:
            frames.append(team_frame)

    if not frames:
        return pd.DataFrame()

    frame = pd.concat(frames, ignore_index=True)
    if season is not None:
        frame["season"] = season
    return frame


def time_split(
    frame: pd.DataFrame,
    train_seasons: list[int],
    test_seasons: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a training frame into train/test partitions by season.

    A season-based holdout (rather than a random split) keeps the evaluation
    honest for time-series data: the model is tested on seasons it never saw.

    Args:
        frame: Training frame carrying a ``season`` column.
        train_seasons: Seasons to place in the training partition.
        test_seasons: Seasons to place in the test partition.

    Returns:
        ``(train, test)`` frames.
    """
    train = frame[frame["season"].isin(train_seasons)].reset_index(drop=True)
    test = frame[frame["season"].isin(test_seasons)].reset_index(drop=True)
    return train, test


def save_dataset(frame: pd.DataFrame, name: str) -> Path:
    """Persist ``frame`` as ``<name>.parquet`` under the cache data dir."""
    path = data_dir() / f"{name}.parquet"
    frame.to_parquet(path, index=False)
    logger.info("saved dataset %s (%d rows) to %s", name, len(frame), path)
    return path


def load_dataset(name: str) -> pd.DataFrame:
    """Load a dataset previously written by :func:`save_dataset`."""
    return pd.read_parquet(data_dir() / f"{name}.parquet")


def load_season_gamelogs(season: int, source_dir: str | Path = "data") -> pd.DataFrame:
    """Load and concatenate per-team basic gamelog CSVs for one season.

    Reads files named ``<team>_gamelogs_basic_<season-1>_<season>.csv`` from
    ``source_dir`` (the historical scrape layout under ``data/``).

    Raises:
        FileNotFoundError: No matching CSVs were found for ``season``.
    """
    pattern = f"*_gamelogs_basic_{season - 1}_{season}.csv"
    paths = sorted(Path(source_dir).glob(pattern))
    if not paths:
        raise FileNotFoundError(
            f"no gamelog CSVs matching {pattern!r} under {source_dir}"
        )
    return pd.concat((pd.read_csv(p) for p in paths), ignore_index=True)


def load_conferences(season: int, source_dir: str | Path = "data") -> dict[str, str]:
    """Load a season's ``{team: conference}`` map written by the scraper.

    Reads ``conferences_<season>.json`` from ``source_dir``. A missing file is
    not an error -- it returns ``{}`` so conference features simply stay off.
    """
    path = Path(source_dir) / f"conferences_{season}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def build_training_frame(
    seasons: list[int],
    source_dir: str | Path = "data",
    skip_first_n: int = 10,
) -> pd.DataFrame:
    """Assemble a multi-season training frame from on-disk gamelog CSVs.

    Loads each season's gamelogs (:func:`load_season_gamelogs`), builds its
    feature frame (:func:`build_feature_frame`) -- applying the season's
    conference map (:func:`load_conferences`) when present -- and stacks them.
    """
    frames = []
    for season in seasons:
        gamelogs = load_season_gamelogs(season, source_dir=source_dir)
        frames.append(
            build_feature_frame(
                gamelogs,
                season=season,
                skip_first_n=skip_first_n,
                conferences=load_conferences(season, source_dir=source_dir) or None,
            )
        )
    return pd.concat(frames, ignore_index=True)
