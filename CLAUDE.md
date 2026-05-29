# CLAUDE.md

Guidance for working in this repo.

## What this is

`majerus` predicts college-basketball game outcomes end to end: scrape
sports-reference gamelogs → engineer features → train a calibrated
win-probability model → size a bet with the Kelly criterion. Python 3.12+,
managed with `uv`.

## Architecture (src/majerus/)

Data flows left to right; each module has one job.

- `scrape.py` — fetch basic + advanced gamelogs from sports-reference.com.
  Tables are comment-wrapped with two-level MultiIndex headers; ids are
  `team_game_log` / `team_advanced_game_log`. `_get` adds a default User-Agent,
  timeout, and 429/5xx retry. Returns the canonical lowercase schema.
- `names.py` / `seasons.py` — team/conference name normalization and season
  boundary dates, loaded from `data/*.json` (shipped in the wheel).
- `features.py` — `add_per_game_metrics` (KenPom: possessions, off/def
  efficiency, four factors), `build_team_features` (aggregate a team's *prior*
  games + opponent mirror + form/rest/streak context — leakage-free),
  `build_matchup_features` (one row for an **unplayed** game).
- `dataset.py` — `build_feature_frame` / `build_training_frame` (from the
  on-disk gamelog CSVs), `time_split` (season holdout), parquet save/load, and
  the column contract: `TARGET`, `CATEGORICAL_FEATURES`,
  `numeric_feature_columns` (excludes target, leakage `total_score`, metadata).
- `models.py` — `build_pipeline` (StandardScaler + OneHotEncoder + optional
  feature selection + estimator), `train` (GridSearch + calibration on
  **forward-chaining** CV), `evaluate`, `compare_models`, save/load
  (joblib + JSON sidecar), `predict_win_prob` → feeds `wager.kelly_stake`.
- `wager.py` — `kelly_stake` and odds conversions.
- `cli.py` — typer `app` (the `majerus` console script): scrape, build-dataset,
  train, evaluate, compare, predict.
- `_paths.py` (cache/data/models dirs), `_logging.py` (CLI logging), `plots.py`
  (classifier-inspection plots).

## Conventions

- **Temporal integrity is the cardinal rule.** Features use only prior games;
  CV is forward-chaining (`_time_series_splits`, past→future); the final
  holdout is a season `time_split`. Never let future data inform a past
  prediction (no random KFold / GroupKFold on this data).
- **TDD, vertical slices.** One behavior at a time: RED (one failing test
  through the public API) → GREEN (minimal code) → refactor when green. Don't
  batch all tests then all code.
- Test behavior through public interfaces; mock only at boundaries (HTTP via
  VCR cassettes). Coverage gate is 85% (`[tool.coverage.report] fail_under`).
- Work lands as numbered `Cn:` commits on the `modernization` branch; `make
  lint` and `make test` must pass before committing.

## Commands

`make dev` (setup) · `make test` · `make test-cov` · `make lint` · `make fmt`
· `make cassettes-record` (re-record scraper VCR cassettes).

## Gotchas

- **xgboost on macOS** needs `brew install libomp` (the native lib dlopen's
  `libomp.dylib` at import). logreg/rf work without it; tests skip xgb when it
  can't load.
- **Historical `data/` CSVs** store unplayed games as the literal string
  `"NAN"`, which pandas does *not* read as NA — numeric columns arrive as
  `object`. Coerce with `pd.to_numeric(..., errors="coerce")` before arithmetic
  (see `features.add_per_game_metrics` and `build_team_features`).
- **`data/` is gitignored** (a local scrape cache); a fresh clone has no
  gamelogs until you `majerus scrape` / restore them. Tests use synthetic
  fixtures, so they don't need it.
