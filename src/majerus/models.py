"""Win-probability modelling: pipelines, training, calibration, persistence.

A model is an sklearn :class:`~sklearn.pipeline.Pipeline` that scales the
numeric features, one-hot encodes the binary context features, optionally
selects features, and fits a classifier -- all inside the pipeline so scaling
and selection are refit per CV fold (no leakage). :func:`train` tunes
hyperparameters with season-aware cross-validation and calibrates the result so
``predict_proba`` returns trustworthy win probabilities to feed
:func:`majerus.wager.kelly_stake`.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import dataset
from ._paths import models_dir

logger = logging.getLogger(__name__)

__all__ = [
    "build_pipeline",
    "compare_models",
    "evaluate",
    "load_metadata",
    "load_model",
    "predict_win_prob",
    "save_model",
    "train",
]

ESTIMATORS = ("logreg", "rf", "xgb")

# Hyperparameter search grids, keyed by estimator (pipeline step is "clf").
_PARAM_GRIDS = {
    "logreg": {"clf__C": np.logspace(-3, 2, 6)},
    "rf": {
        "clf__n_estimators": [300, 600],
        "clf__max_depth": [4, 8, None],
    },
    "xgb": {
        "clf__n_estimators": [300, 600],
        "clf__max_depth": [3, 5],
        "clf__learning_rate": [0.03, 0.1],
    },
}


def _make_selector(selection):
    """Construct an in-pipeline feature selector from a keyword or instance."""
    if hasattr(selection, "fit"):  # already a transformer
        return selection
    if selection == "variance":
        return VarianceThreshold()
    if selection == "model":
        return SelectFromModel(
            LogisticRegression(
                penalty="l1",
                solver="liblinear",
                class_weight="balanced",
                max_iter=2000,
            )
        )
    raise ValueError(
        f"unknown selection {selection!r}; use 'variance', 'model', "
        "or a selector instance"
    )


def _make_estimator(estimator: str):
    """Construct a classifier by name (one of :data:`ESTIMATORS`)."""
    if estimator == "logreg":
        return LogisticRegression(max_iter=2000, class_weight="balanced")
    if estimator == "rf":
        return RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=0, n_jobs=-1
        )
    if estimator == "xgb":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "xgboost is required for estimator='xgb'; install the 'xgb' extra"
            ) from exc
        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            eval_metric="logloss",
            random_state=0,
            n_jobs=-1,
        )
    raise ValueError(f"unknown estimator {estimator!r}; choose from {ESTIMATORS}")


def build_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    estimator: str = "logreg",
    selection=None,
) -> Pipeline:
    """Assemble a preprocessing (+ optional selection) + classifier pipeline.

    Scaling and feature selection live inside the pipeline so they are refit on
    each CV fold rather than on the whole dataset (no leakage).

    Args:
        numeric_features: Columns to standard-scale.
        categorical_features: Binary context columns to one-hot encode.
        estimator: One of :data:`ESTIMATORS`.
        selection: Optional feature selector -- ``"variance"``, ``"model"``,
            or any selector instance (e.g. ``SelectKBest(...)``). ``None``
            disables selection.

    Returns:
        An unfitted sklearn :class:`~sklearn.pipeline.Pipeline`.
    """
    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )
    steps = [("preprocess", preprocess)]
    if selection is not None:
        steps.append(("select", _make_selector(selection)))
    steps.append(("clf", _make_estimator(estimator)))
    return Pipeline(steps)


def _time_series_splits(
    frame: pd.DataFrame, n_splits: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Forward-chaining (expanding-window) CV folds in chronological order.

    Rows are ordered by ``(season, Date)`` and split with
    :class:`~sklearn.model_selection.TimeSeriesSplit`, so every fold trains on
    strictly earlier games and validates on strictly later ones -- mirroring
    deployment (past predicts future) and preventing future->past leakage in
    model selection. Returns ``(train_idx, test_idx)`` positional-index pairs
    into ``frame``'s row order.
    """
    sort_cols = [c for c in ("season", "Date") if c in frame.columns]
    if sort_cols:
        order = (
            frame.reset_index(drop=True)
            .sort_values(sort_cols, kind="stable")
            .index.to_numpy()
        )
    else:
        order = np.arange(len(frame))

    n_splits = max(2, min(n_splits, len(frame) - 1))
    splitter = TimeSeriesSplit(n_splits=n_splits)
    return [(order[train], order[test]) for train, test in splitter.split(order)]


def _score_proba(y_true, proba: np.ndarray) -> dict[str, float]:
    """Accuracy / log-loss / ROC-AUC / Brier for positive-class probabilities."""
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "log_loss": float(log_loss(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
    }


def train(
    frame: pd.DataFrame,
    estimator: str = "logreg",
    selection=None,
    cv: int = 5,
    search: bool = True,
    calibrate: bool = True,
    calibration_method: str = "sigmoid",
    n_jobs: int = -1,
):
    """Train, tune, and calibrate a win-probability model on a training frame.

    Hyperparameters are tuned with forward-chaining (expanding-window)
    cross-validation in chronological order, so every fold trains on the past
    and validates on the future -- the same direction as deployment. The tuned
    pipeline is then calibrated (on the same forward-chaining folds) so
    ``predict_proba`` yields trustworthy probabilities.

    Args:
        frame: Training frame from :mod:`majerus.dataset`.
        estimator: One of :data:`ESTIMATORS`.
        selection: Optional in-pipeline feature selector (see
            :func:`build_pipeline`).
        cv: Number of cross-validation folds.
        search: Tune hyperparameters via grid search (else fit defaults).
        calibrate: Wrap the tuned model in probability calibration.
        calibration_method: ``"sigmoid"`` (Platt) or ``"isotonic"``.
        n_jobs: Parallelism for the grid search.

    Returns:
        A fitted estimator exposing ``predict``/``predict_proba``.
    """
    numeric = dataset.numeric_feature_columns(frame)
    categorical = dataset.CATEGORICAL_FEATURES
    x = frame[numeric + categorical]
    y = frame[dataset.TARGET]

    pipe = build_pipeline(
        numeric, categorical, estimator=estimator, selection=selection
    )
    splits = _time_series_splits(frame, cv)

    if search:
        grid = GridSearchCV(
            pipe,
            _PARAM_GRIDS[estimator],
            scoring="neg_log_loss",
            cv=splits,
            n_jobs=n_jobs,
        )
        grid.fit(x, y)
        logger.info(
            "%s best CV neg-log-loss %.4f with %s",
            estimator,
            grid.best_score_,
            grid.best_params_,
        )
        best = grid.best_estimator_
    else:
        best = pipe.fit(x, y)

    if not calibrate:
        return best

    # Calibrate on the same forward-chaining folds so the calibrator, too, is
    # only ever fit on out-of-time predictions (no future leakage).
    calibrated = CalibratedClassifierCV(best, method=calibration_method, cv=splits)
    calibrated.fit(x, y)
    return calibrated


def evaluate(model, x: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Score a fitted model's win-probability predictions.

    Returns:
        ``{"accuracy", "log_loss", "roc_auc", "brier"}`` -- discrimination
        (accuracy, ROC-AUC) and probability quality (log loss, Brier).
    """
    return _score_proba(y, model.predict_proba(x)[:, 1])


def save_model(model, name: str, metadata: dict | None = None) -> Path:
    """Persist a model (joblib) plus a JSON metadata sidecar under the models dir.

    The sidecar always records the save time and library versions; any
    caller-supplied ``metadata`` (estimator, train seasons, metrics, ...) is
    merged in.

    Returns:
        Path to the written ``<name>.joblib`` blob.
    """
    mdir = models_dir()
    model_path = mdir / f"{name}.joblib"
    joblib.dump(model, model_path)

    meta = {
        "name": name,
        "saved_at": datetime.now(UTC).isoformat(),
        "sklearn_version": sklearn.__version__,
        **(metadata or {}),
    }
    (mdir / f"{name}.json").write_text(json.dumps(meta, indent=2, default=str))
    logger.info("saved model %s to %s", name, model_path)
    return model_path


def load_model(name: str):
    """Load a model previously written by :func:`save_model`."""
    return joblib.load(models_dir() / f"{name}.joblib")


def load_metadata(name: str) -> dict:
    """Load the JSON metadata sidecar for a saved model."""
    return json.loads((models_dir() / f"{name}.json").read_text())


def predict_win_prob(model, features: pd.DataFrame) -> float | np.ndarray:
    """Return calibrated win probability/-ies for one or more games.

    Output feeds :func:`majerus.wager.kelly_stake` for bet sizing.

    Args:
        model: A fitted model from :func:`train` / :func:`load_model`.
        features: Feature rows with the columns the model was trained on.

    Returns:
        A single ``float`` when given one row, else a 1-D array of P(win).
    """
    proba = model.predict_proba(features)[:, 1]
    return float(proba[0]) if len(proba) == 1 else proba


def compare_models(
    frame: pd.DataFrame,
    estimators: tuple[str, ...] = ESTIMATORS,
    cv: int = 5,
) -> pd.DataFrame:
    """Cross-validate several estimators and tabulate their metrics.

    Each estimator's default pipeline is scored on forward-chaining folds
    (:func:`_time_series_splits`) -- always training on the past and validating
    on the future -- a fast, leakage-free way to pick a backend before
    committing to a full :func:`train` run. Metrics are averaged across folds.

    Returns:
        A DataFrame indexed by estimator name with ``accuracy``, ``log_loss``,
        ``roc_auc``, and ``brier`` columns, sorted by ROC-AUC (best first).
    """
    numeric = dataset.numeric_feature_columns(frame)
    categorical = dataset.CATEGORICAL_FEATURES
    x = frame[numeric + categorical]
    y = frame[dataset.TARGET]
    splits = _time_series_splits(frame, cv)

    rows = {}
    for estimator in estimators:
        fold_scores = []
        for train_idx, test_idx in splits:
            pipe = clone(build_pipeline(numeric, categorical, estimator=estimator))
            pipe.fit(x.iloc[train_idx], y.iloc[train_idx])
            proba = pipe.predict_proba(x.iloc[test_idx])[:, 1]
            fold_scores.append(_score_proba(y.iloc[test_idx], proba))
        rows[estimator] = {
            metric: float(np.mean([s[metric] for s in fold_scores]))
            for metric in ("accuracy", "log_loss", "roc_auc", "brier")
        }
    return pd.DataFrame.from_dict(rows, orient="index").sort_values(
        "roc_auc", ascending=False
    )
