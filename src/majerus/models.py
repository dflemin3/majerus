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
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    StratifiedKFold,
    cross_val_predict,
)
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


def _season_aware_cv(frame: pd.DataFrame, n_splits: int):
    """Return a ``(splitter, groups)`` pair for cross-validation.

    Uses :class:`GroupKFold` over seasons when at least two are present (so no
    season straddles a fold), else a stratified split.
    """
    if "season" in frame and frame["season"].nunique() >= 2:
        n = min(n_splits, frame["season"].nunique())
        return GroupKFold(n_splits=n), frame["season"].to_numpy()
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0), None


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

    Hyperparameters are tuned with season-aware cross-validation (so the model
    is validated on seasons it didn't train on), and the tuned pipeline is
    calibrated so ``predict_proba`` yields trustworthy probabilities.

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
    splitter, groups = _season_aware_cv(frame, cv)

    if search:
        grid = GridSearchCV(
            pipe,
            _PARAM_GRIDS[estimator],
            scoring="neg_log_loss",
            cv=splitter,
            n_jobs=n_jobs,
        )
        grid.fit(x, y, groups=groups)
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

    # Recalibrate a fresh clone of the tuned pipeline via cross-validation.
    calibrated = CalibratedClassifierCV(best, method=calibration_method, cv=min(cv, 3))
    calibrated.fit(x, y)
    return calibrated


def evaluate(model, x: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Score a fitted model's win-probability predictions.

    Returns:
        ``{"accuracy", "log_loss", "roc_auc", "brier"}`` -- discrimination
        (accuracy, ROC-AUC) and probability quality (log loss, Brier).
    """
    proba = model.predict_proba(x)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "log_loss": float(log_loss(y, proba)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "brier": float(brier_score_loss(y, proba)),
    }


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

    Each estimator's default pipeline is scored with out-of-fold predictions
    under season-aware cross-validation -- a fast, leakage-free way to pick a
    backend before committing to a full :func:`train` run.

    Returns:
        A DataFrame indexed by estimator name with ``accuracy``, ``log_loss``,
        ``roc_auc``, and ``brier`` columns, sorted by ROC-AUC (best first).
    """
    numeric = dataset.numeric_feature_columns(frame)
    categorical = dataset.CATEGORICAL_FEATURES
    x = frame[numeric + categorical]
    y = frame[dataset.TARGET]
    splitter, groups = _season_aware_cv(frame, cv)

    rows = {}
    for estimator in estimators:
        pipe = build_pipeline(numeric, categorical, estimator=estimator)
        proba = cross_val_predict(
            pipe, x, y, cv=splitter, groups=groups, method="predict_proba"
        )[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows[estimator] = {
            "accuracy": float(accuracy_score(y, pred)),
            "log_loss": float(log_loss(y, proba)),
            "roc_auc": float(roc_auc_score(y, proba)),
            "brier": float(brier_score_loss(y, proba)),
        }
    return pd.DataFrame.from_dict(rows, orient="index").sort_values(
        "roc_auc", ascending=False
    )
