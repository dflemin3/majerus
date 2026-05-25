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
    """Redirect the package data + models cache dirs into a tmp_path.

    Sets MAJERUS_DATA_DIR and MAJERUS_MODELS_DIR so that any code using
    ``majerus._paths`` writes into an isolated location during tests.
    """
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    data_dir.mkdir()
    models_dir.mkdir()
    monkeypatch.setenv("MAJERUS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MAJERUS_MODELS_DIR", str(models_dir))
    return tmp_path


@pytest.fixture
def synthetic_binary() -> tuple[np.ndarray, np.ndarray]:
    """200-row, 8-feature binary classification problem with fixed seed."""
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


@pytest.fixture
def tiny_gamelog_df() -> pd.DataFrame:
    """A 30-row single-team game log matching the scraper output schema.

    Columns mirror the lowercase snake_case names the scraper emits:
    ``team``, ``opponent``, ``location``, ``team_points``, ``opponent_points``,
    plus a handful of basic stats. Enough rows for ``build_team_features``
    to produce features past the ``skip_first_n=10`` warmup window.
    """
    rng = np.random.default_rng(7)
    n = 30
    teams = ["duke"] * n
    opponents = [f"opp_{i:02d}" for i in range(n)]
    locations = (["H"] * 15) + (["A"] * 10) + (["N"] * 5)
    team_points = rng.integers(60, 95, size=n)
    opp_points = rng.integers(55, 92, size=n)
    return pd.DataFrame(
        {
            "team": teams,
            "opponent": opponents,
            "location": locations,
            "team_points": team_points,
            "opponent_points": opp_points,
            "fga": rng.integers(50, 80, size=n).astype(float),
            "fg_pct": rng.uniform(0.35, 0.55, size=n),
            "tp_pct": rng.uniform(0.25, 0.45, size=n),
            "ft_pct": rng.uniform(0.6, 0.85, size=n),
            "trb_pct": rng.uniform(40.0, 60.0, size=n),
            "ast_pct": rng.uniform(40.0, 65.0, size=n),
            "stl_pct": rng.uniform(5.0, 13.0, size=n),
            "blk_pct": rng.uniform(5.0, 15.0, size=n),
            "tov_pct": rng.uniform(10.0, 22.0, size=n),
            "orb_pct": rng.uniform(20.0, 38.0, size=n),
            "drb_pct": rng.uniform(60.0, 80.0, size=n),
            "efg_pct": rng.uniform(0.4, 0.58, size=n),
            "ts_pct": rng.uniform(0.45, 0.62, size=n),
            "ft_fga": rng.uniform(0.15, 0.35, size=n),
            "ftr": rng.uniform(0.2, 0.4, size=n),
            "tpar": rng.uniform(0.2, 0.5, size=n),
            "pf": rng.integers(10, 25, size=n).astype(float),
        }
    )
