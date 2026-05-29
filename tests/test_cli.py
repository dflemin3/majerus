"""Smoke tests for the typer CLI (commands wired to the pipeline)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from majerus import cli, dataset, models

runner = CliRunner()


def test_predict_reports_probability_and_kelly(
    tiny_gamelog_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`predict` builds a matchup, scores it, and suggests a Kelly stake."""
    frame = dataset.build_feature_frame(tiny_gamelog_df, season=2024, skip_first_n=2)
    model = models.train(frame, estimator="logreg", search=False, calibrate=False)
    monkeypatch.setattr(
        cli.dataset, "load_season_gamelogs", lambda *a, **k: tiny_gamelog_df
    )
    monkeypatch.setattr(cli.models, "load_model", lambda *a, **k: model)

    result = runner.invoke(
        cli.app,
        ["predict", "duke", "kansas", "--season", "2024", "--odds", "-110"],
    )

    assert result.exit_code == 0, result.stdout
    assert "P(duke beats kansas)" in result.stdout
    assert "Kelly stake" in result.stdout


def test_build_dataset_writes_parquet(
    tiny_gamelog_df: pd.DataFrame, tmp_cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`build-dataset` persists a dataset under the cache dir."""
    frame = dataset.build_feature_frame(tiny_gamelog_df, season=2024, skip_first_n=2)
    monkeypatch.setattr(cli.dataset, "build_training_frame", lambda *a, **k: frame)

    result = runner.invoke(cli.app, ["build-dataset", "2024", "--name", "cli_ds"])

    assert result.exit_code == 0, result.stdout
    assert dataset.load_dataset("cli_ds").shape[0] == len(frame)


def test_train_saves_model(
    model_frame: pd.DataFrame, tmp_cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`train` fits on a saved dataset and persists a model + metadata."""
    monkeypatch.setattr(cli.dataset, "load_dataset", lambda *a, **k: model_frame)

    result = runner.invoke(
        cli.app, ["train", "--estimator", "logreg", "--name", "cli_model"]
    )

    assert result.exit_code == 0, result.stdout
    assert models.load_metadata("cli_model")["estimator"] == "logreg"


def test_scrape_writes_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`scrape` writes a team's gamelogs to a CSV in the output dir."""
    fake = pd.DataFrame({"team": ["duke"], "opponent": ["kansas"], "team_won": [1]})
    monkeypatch.setattr(cli.scrape, "scrape_team_combined", lambda *a, **k: fake)

    result = runner.invoke(
        cli.app, ["scrape", "2024", "--team", "duke", "--out", str(tmp_path)]
    )

    assert result.exit_code == 0, result.stdout
    assert (tmp_path / "duke_gamelogs_basic_2023_2024.csv").exists()


def test_no_args_shows_help() -> None:
    """Bare invocation shows help (no_args_is_help)."""
    result = runner.invoke(cli.app, [])
    assert "Commands" in result.stdout
