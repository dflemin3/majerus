# majerus

Machine-learning predictions for college-basketball games.

`majerus` scrapes per-game team logs from sports-reference.com, engineers
leakage-free, KenPom-style features, trains a calibrated win-probability model,
and turns that probability into a Kelly-criterion bet size — end to end, from
the command line.

Requires **Python 3.12+**. Dependencies are managed with [uv](https://docs.astral.sh/uv/).

## Install

```bash
git clone https://github.com/dflemin3/majerus
cd majerus
uv sync --all-extras      # runtime + dev (+ xgboost) into .venv
```

### xgboost on macOS

XGBoost is an optional backend (the `xgb` extra). On macOS its native library
needs the OpenMP runtime, which isn't bundled:

```bash
brew install libomp
```

Without it, `import xgboost` fails to load; the `logreg` and `rf` backends work
regardless. Linux wheels (including CI) ship a usable OpenMP runtime.

## Pipeline

```
scrape  ──►  build-dataset  ──►  train  ──►  predict ──► (kelly stake)
gamelogs     feature frame      model       P(win)
```

- **`majerus.scrape`** — basic + advanced gamelogs from sports-reference (VCR-tested, retrying, schema-validated).
- **`majerus.features`** — per-game KenPom-style metrics (possessions, off/def efficiency, four factors) aggregated over each team's *prior* games, mirrored for the opponent, plus form/rest/streak context. `build_matchup_features` builds a row for an unplayed game.
- **`majerus.dataset`** — assemble/persist a training frame; season-based `time_split`.
- **`majerus.models`** — scaler + one-hot + optional feature selection + estimator pipeline; `train` tunes with forward-chaining (past→future) CV and calibrates; `evaluate`, `compare_models`, save/load, `predict_win_prob`.
- **`majerus.wager`** — `kelly_stake` and odds conversions.

## CLI

```bash
# 1. Scrape a team's gamelogs (writes data/<team>_gamelogs_basic_<y-1>_<y>.csv)
uv run majerus scrape 2024 --team duke

# 2. Build a training dataset from on-disk gamelogs (one or more seasons)
uv run majerus build-dataset 2022 2023 2024 --name training

# 3. Train + calibrate a model, optionally holding a season out for metrics
uv run majerus train --dataset training --estimator xgb --name model --test-season 2024

# 4. Compare backends with forward-chaining cross-validation
uv run majerus compare --dataset training --estimators logreg,rf,xgb

# 5. Predict an (unplayed) matchup and size a bet from the odds
uv run majerus predict duke kansas --season 2024 --model model --odds -150
# -> P(duke beats kansas) = 0.77
#    Kelly stake @ -150: 0.43 of bankroll
```

A trained model holds out cleanly: on real 2022+2023 data tested on the unseen
2024 season, logistic regression reaches ~0.69 accuracy / 0.76 ROC-AUC.

## Development

```bash
make dev        # install all extras + pre-commit hooks
make test       # pytest
make test-cov   # pytest with coverage (gate: 85%)
make lint       # ruff check + ruff format --check
make fmt        # ruff format + ruff check --fix
```

Scraper tests replay recorded VCR cassettes and run offline; live checks are
marked `network` and run only with `MAJERUS_RUN_NETWORK=1`. Re-record cassettes
with `make cassettes-record`.
