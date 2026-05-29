"""Smoke tests for the typer CLI (commands wired to the pipeline)."""

from __future__ import annotations

import json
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


def test_scrape_all_loops_skips_existing_and_tolerates_gaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`scrape-all` loops teams, resumes past existing files, survives `None`."""
    teams = ["duke", "kansas", "kentucky"]
    monkeypatch.setattr(cli.names, "all_teams", lambda: teams)

    calls: list[tuple[str, int]] = []

    def fake_combined(team: str, season: int, **kwargs: object) -> pd.DataFrame | None:
        calls.append((team, season))
        if team == "kentucky":
            return None  # team didn't play D1 that season
        return pd.DataFrame({"team": [team], "opponent": ["x"], "team_won": [1]})

    monkeypatch.setattr(cli.scrape, "scrape_team_combined", fake_combined)

    # Pre-create one output to prove it is skipped (resume), not re-scraped.
    existing = tmp_path / "duke_gamelogs_basic_2022_2023.csv"
    existing.write_text("preexisting")

    result = runner.invoke(
        cli.app,
        ["scrape-all", "2023", "2023", "--out", str(tmp_path), "--delay", "0"],
    )

    assert result.exit_code == 0, result.stdout
    assert ("duke", 2023) not in calls  # already on disk -> skipped
    assert ("kansas", 2023) in calls
    assert (tmp_path / "kansas_gamelogs_basic_2022_2023.csv").exists()
    assert not (tmp_path / "kentucky_gamelogs_basic_2022_2023.csv").exists()
    assert existing.read_text() == "preexisting"  # untouched


def test_scrape_all_survives_a_failing_team(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception scraping one team doesn't halt the whole run."""
    monkeypatch.setattr(cli.names, "all_teams", lambda: ["duke", "kansas"])

    def fake_combined(team: str, season: int, **kwargs: object) -> pd.DataFrame:
        if team == "duke":
            raise RuntimeError("boom")
        return pd.DataFrame({"team": [team], "opponent": ["x"], "team_won": [1]})

    monkeypatch.setattr(cli.scrape, "scrape_team_combined", fake_combined)

    result = runner.invoke(
        cli.app, ["scrape-all", "2024", "2024", "--out", str(tmp_path), "--delay", "0"]
    )

    assert result.exit_code == 0, result.stdout
    assert (tmp_path / "kansas_gamelogs_basic_2023_2024.csv").exists()


def test_scrape_conferences_writes_json_per_season(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`scrape-conferences` writes a conferences_<season>.json per season."""
    monkeypatch.setattr(
        cli.scrape, "scrape_conferences", lambda season, **k: {"duke": "acc"}
    )

    result = runner.invoke(
        cli.app,
        ["scrape-conferences", "2024", "2024", "--out", str(tmp_path), "--delay", "0"],
    )

    assert result.exit_code == 0, result.stdout
    data = json.loads((tmp_path / "conferences_2024.json").read_text())
    assert data == {"duke": "acc"}


def test_no_args_shows_help() -> None:
    """Bare invocation shows help (no_args_is_help)."""
    result = runner.invoke(cli.app, [])
    assert "Commands" in result.stdout
