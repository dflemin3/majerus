"""Shared pytest fixtures for the majerus test suite."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def tmp_cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect package data + models cache dirs into tmp_path."""
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    data_dir.mkdir()
    models_dir.mkdir()
    monkeypatch.setenv("MAJERUS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MAJERUS_MODELS_DIR", str(models_dir))
    return tmp_path


@pytest.fixture
def synthetic_binary() -> tuple[np.ndarray, np.ndarray]:
    """200-row, 8-feature binary classification problem (seeded)."""
    rng = np.random.default_rng(42)
    n, p = 200, 8
    x = rng.standard_normal((n, p))
    coef = rng.standard_normal(p)
    logits = x @ coef
    y = (logits > 0).astype(int)
    return x, y


@pytest.fixture(autouse=True)
def _quiet_mpl(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run matplotlib headless in tests."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    yield


@pytest.fixture(scope="module")
def vcr_config() -> dict:
    """Keep recorded cassettes free of volatile request/response headers."""
    return {"filter_headers": ["user-agent", "cookie", "set-cookie"]}


@pytest.fixture
def model_frame() -> pd.DataFrame:
    """A training-frame-shaped DataFrame for modelling tests (seeded).

    Mirrors what ``dataset.build_feature_frame`` emits: numeric feature
    columns, the binary categorical context features, a learnable
    ``team_won`` target, a ``season`` group column, and string metadata.
    """
    rng = np.random.default_rng(0)
    n = 240
    data = {f"feat_{i}": rng.standard_normal(n) for i in range(8)}
    df = pd.DataFrame(data)
    df["team_at_home"] = rng.integers(0, 2, n)
    df["neutral_site"] = rng.integers(0, 2, n)
    logits = 1.5 * df["feat_0"] - df["feat_1"] + 0.5 * df["team_at_home"]
    df["team_won"] = (logits + 0.5 * rng.standard_normal(n) > 0).astype(int)
    df["season"] = rng.choice([2022, 2023, 2024], size=n)
    df["team_name"] = "team-x"
    df["opponent_name"] = "team-y"
    df["Date"] = pd.Timestamp("2024-01-01")
    return df


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip ``network``-marked tests unless MAJERUS_RUN_NETWORK is set."""
    if os.environ.get("MAJERUS_RUN_NETWORK"):
        return
    skip_network = pytest.mark.skip(reason="set MAJERUS_RUN_NETWORK=1 to run")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip_network)


# ---------------------------------------------------------------------------
# Game-log fixtures
# ---------------------------------------------------------------------------

_BASIC_STAT_COLS = (
    "FG",
    "FGA",
    "FG%",
    "3P",
    "3PA",
    "3P%",
    "FT",
    "FTA",
    "FT%",
    "ORB",
    "TRB",
    "AST",
    "STL",
    "BLK",
    "TOV",
    "PF",
)
_OPP_STAT_COLS = (
    "opp_fg",
    "opp_fga",
    "opp_fg%",
    "opp_3p",
    "opp_3pa",
    "opp_3p%",
    "opp_ft",
    "opp_fta",
    "opp_ft%",
    "opp_orb",
    "opp_trb",
    "opp_ast",
    "opp_stl",
    "opp_blk",
    "opp_tov",
    "opp_pf",
)


def _synthetic_team_season(
    team: str,
    opponents: list[str],
    rng: np.random.Generator,
    start_date: str = "2023-11-07",
) -> pd.DataFrame:
    """One team's season: plays each opponent twice (home/away)."""
    games = []
    for opp in opponents:
        for loc in ("H", "A"):
            games.append((team, opp, loc))
    n = len(games)
    dates = pd.date_range(start=start_date, periods=n, freq="3D")
    team_points = rng.integers(60, 95, size=n)
    opp_points = rng.integers(55, 92, size=n)
    rows = {
        "Date": dates,
        "team": [g[0] for g in games],
        "opponent": [g[1] for g in games],
        "location": [g[2] for g in games],
        "team_points": team_points.astype(float),
        "opponent_points": opp_points.astype(float),
        "team_won": (team_points > opp_points).astype(int),
    }
    for col in _BASIC_STAT_COLS:
        if col.endswith("%"):
            rows[col] = rng.uniform(0.3, 0.6, size=n)
        else:
            rows[col] = rng.integers(5, 40, size=n).astype(float)
    for col in _OPP_STAT_COLS:
        if col.endswith("%"):
            rows[col] = rng.uniform(0.3, 0.6, size=n)
        else:
            rows[col] = rng.integers(5, 40, size=n).astype(float)
    return pd.DataFrame(rows)


@pytest.fixture
def tiny_gamelog_df() -> pd.DataFrame:
    """A multi-team mini-season matching the scraper's output schema.

    Four teams (``team_a``..``team_d``) each play the other three twice
    (home/away). Columns match what ``majerus.scrape.scrape_team_basic``
    emits: lowercase metadata (``team``, ``opponent``, ``location``,
    ``team_points``, ``opponent_points``, ``team_won``), uppercase basic
    stat columns (``FGA``, ``FG%``, ...), and ``opp_*`` lowercase opponent
    columns. ``Date`` is a real datetime column.
    """
    rng = np.random.default_rng(7)
    teams = ["duke", "north-carolina", "kansas", "kentucky"]
    frames = [
        _synthetic_team_season(t, [o for o in teams if o != t], rng) for t in teams
    ]
    return pd.concat(frames, ignore_index=True)
