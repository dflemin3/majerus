"""Command-line interface for majerus.

Wires the pipeline end to end: ``scrape`` gamelogs, ``build-dataset`` features,
``train`` / ``evaluate`` / ``compare`` models, and ``predict`` an unplayed
matchup's win probability (optionally sized with the Kelly criterion).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer

from . import dataset, features, models, names, scrape
from ._logging import configure_logging
from .wager import kelly_stake

app = typer.Typer(
    help="College-basketball win prediction.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def _main() -> None:
    """Configure logging for every invocation."""
    configure_logging()


@app.command(name="scrape")
def scrape_cmd(
    season: int = typer.Argument(..., help="Season the games end in (e.g. 2024)."),
    team: str = typer.Option(..., "--team", help="Team to scrape."),
    out: Path = typer.Option(Path("data"), "--out", help="Directory for CSVs."),
) -> None:
    """Scrape one team's combined gamelogs and write a CSV."""
    df = scrape.scrape_team_combined(team, season)
    if df is None:
        typer.echo(f"no data for {team} {season}")
        raise typer.Exit(1)
    out.mkdir(parents=True, exist_ok=True)
    slug = df["team"].iloc[0]
    path = out / f"{slug}_gamelogs_basic_{season - 1}_{season}.csv"
    df.to_csv(path, index=False)
    typer.echo(f"wrote {len(df)} games to {path}")


@app.command(name="scrape-all")
def scrape_all(
    start_season: int = typer.Argument(..., help="First season (inclusive)."),
    end_season: int = typer.Argument(..., help="Last season (inclusive)."),
    out: Path = typer.Option(Path("data"), "--out", help="Directory for CSVs."),
    delay: float = typer.Option(
        3.0, "--delay", help="Seconds to wait between requests (be polite)."
    ),
) -> None:
    """Batch-scrape every known team across a range of seasons.

    Resumable: existing CSVs are skipped, so an interrupted run can be re-run.
    Teams that did not play D1 in a season (no data) are skipped without error.
    """
    out.mkdir(parents=True, exist_ok=True)
    teams = names.all_teams()
    written = skipped = missing = 0

    for season in range(start_season, end_season + 1):
        for team in teams:
            path = out / f"{team}_gamelogs_basic_{season - 1}_{season}.csv"
            if path.exists():
                skipped += 1
                continue
            try:
                df = scrape.scrape_team_combined(team, season)
            except Exception as exc:  # one bad team shouldn't halt the whole run
                typer.echo(f"  {team} {season}: error ({exc})")
                missing += 1
                continue
            if df is None:
                missing += 1
                continue
            df.to_csv(path, index=False)
            written += 1
            if delay:
                time.sleep(delay)

    typer.echo(
        f"scrape-all {start_season}-{end_season}: "
        f"{written} written, {skipped} skipped, {missing} missing"
    )


@app.command(name="scrape-conferences")
def scrape_conferences(
    start_season: int = typer.Argument(..., help="First season (inclusive)."),
    end_season: int = typer.Argument(..., help="Last season (inclusive)."),
    out: Path = typer.Option(Path("data"), "--out", help="Directory for JSON maps."),
    delay: float = typer.Option(3.0, "--delay", help="Seconds between requests."),
) -> None:
    """Scrape and cache each season's team->conference map (one page per season).

    Writes ``conferences_<season>.json`` under ``out``; consumed automatically
    by ``build-dataset`` to add the ``conference`` / ``conf_game`` features.
    """
    out.mkdir(parents=True, exist_ok=True)
    for season in range(start_season, end_season + 1):
        mapping = scrape.scrape_conferences(season)
        if not mapping:
            typer.echo(f"{season}: no conference data")
            continue
        path = out / f"conferences_{season}.json"
        path.write_text(json.dumps(mapping, indent=2, sort_keys=True))
        typer.echo(f"wrote {len(mapping)} teams to {path}")
        if delay:
            time.sleep(delay)


@app.command(name="build-dataset")
def build_dataset(
    seasons: list[int] = typer.Argument(..., help="Seasons to include."),
    name: str = typer.Option("training", "--name", help="Dataset name."),
    source: Path = typer.Option(Path("data"), "--source", help="Gamelog CSV dir."),
) -> None:
    """Build and persist a training frame from on-disk gamelogs."""
    frame = dataset.build_training_frame(seasons, source_dir=source)
    path = dataset.save_dataset(frame, name)
    typer.echo(f"built {len(frame)} rows from seasons {seasons} -> {path}")


@app.command()
def train(
    dataset_name: str = typer.Option("training", "--dataset", help="Dataset name."),
    estimator: str = typer.Option("logreg", "--estimator", help="logreg|rf|xgb."),
    name: str = typer.Option("model", "--name", help="Saved model name."),
    test_season: int = typer.Option(
        None, "--test-season", help="Hold this season out and report metrics."
    ),
) -> None:
    """Train + calibrate a model on a saved dataset and persist it."""
    frame = dataset.load_dataset(dataset_name)

    metrics = None
    if test_season is not None:
        train_seasons = [
            s for s in sorted(frame["season"].unique()) if s != test_season
        ]
        train_df, test_df = dataset.time_split(frame, train_seasons, [test_season])
        model = models.train(train_df, estimator=estimator)
        cols = dataset.numeric_feature_columns(frame) + dataset.CATEGORICAL_FEATURES
        metrics = models.evaluate(model, test_df[cols], test_df[dataset.TARGET])
        typer.echo(f"holdout {test_season}: {_fmt(metrics)}")
    else:
        model = models.train(frame, estimator=estimator)

    models.save_model(
        model,
        name,
        metadata={
            "estimator": estimator,
            "seasons": sorted(int(s) for s in frame["season"].unique()),
            "test_season": test_season,
            "metrics": metrics,
        },
    )
    typer.echo(f"saved model '{name}' ({estimator})")


@app.command()
def evaluate(
    test_season: int = typer.Argument(..., help="Season to evaluate on."),
    dataset_name: str = typer.Option("training", "--dataset", help="Dataset name."),
    model: str = typer.Option("model", "--model", help="Saved model name."),
) -> None:
    """Evaluate a saved model on one season of a saved dataset."""
    frame = dataset.load_dataset(dataset_name)
    season_df = frame[frame["season"] == test_season]
    cols = dataset.numeric_feature_columns(frame) + dataset.CATEGORICAL_FEATURES
    mdl = models.load_model(model)
    metrics = models.evaluate(mdl, season_df[cols], season_df[dataset.TARGET])
    typer.echo(f"{model} on {test_season}: {_fmt(metrics)}")


@app.command()
def compare(
    dataset_name: str = typer.Option("training", "--dataset", help="Dataset name."),
    estimators: str = typer.Option(
        "logreg,rf", "--estimators", help="Comma-separated estimators."
    ),
) -> None:
    """Cross-validate several estimators and print a metric table."""
    frame = dataset.load_dataset(dataset_name)
    table = models.compare_models(frame, estimators=tuple(estimators.split(",")))
    typer.echo(table.round(4).to_string())


@app.command()
def predict(
    home: str = typer.Argument(..., help="Home team."),
    away: str = typer.Argument(..., help="Away team."),
    season: int = typer.Option(..., "--season", help="Season to read form from."),
    model: str = typer.Option("model", "--model", help="Saved model name."),
    source: Path = typer.Option(Path("data"), "--source", help="Gamelog CSV dir."),
    odds: float = typer.Option(
        None, "--odds", help="American odds for a Kelly stake suggestion."
    ),
    neutral: bool = typer.Option(False, "--neutral", help="Neutral-site game."),
) -> None:
    """Predict the home team's win probability for an unplayed matchup."""
    gamelogs = dataset.load_season_gamelogs(season, source_dir=source)
    row = features.build_matchup_features(
        gamelogs, home, away, team_at_home=not neutral, neutral=neutral
    )
    if row is None:
        typer.echo(f"insufficient prior games for {home} vs {away} in {season}")
        raise typer.Exit(1)

    mdl = models.load_model(model)
    cols = list(getattr(mdl, "feature_names_in_", row.columns))
    p_win = float(models.predict_win_prob(mdl, row[cols]))
    typer.echo(f"P({home} beats {away}) = {p_win:.3f}")

    if odds is not None:
        stake = kelly_stake(p_win, odds)
        typer.echo(f"Kelly stake @ {odds:+g}: {stake:.3f} of bankroll")


def _fmt(metrics: dict[str, float]) -> str:
    return "  ".join(f"{k}={v:.3f}" for k, v in metrics.items())


if __name__ == "__main__":  # pragma: no cover
    app()
