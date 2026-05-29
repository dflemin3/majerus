"""Tests for the modelling layer (pipeline, training, calibration, persistence)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from majerus import dataset, models


def _xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    cols = dataset.numeric_feature_columns(frame) + dataset.CATEGORICAL_FEATURES
    return frame[cols], frame[dataset.TARGET]


def _skip_unless_xgboost_runnable() -> None:
    """Skip if xgboost is missing or can't load its runtime (e.g. no libomp).

    The import itself can raise (the native lib is dlopen'd on import), so the
    whole check is guarded rather than using ``importorskip``.
    """
    try:
        import xgboost as xgb

        xgb.XGBClassifier(n_estimators=2).fit(np.zeros((4, 1)), [0, 1, 0, 1])
    except Exception as exc:
        pytest.skip(f"xgboost not available/runnable: {exc}")


def test_cv_splits_are_forward_chaining(model_frame: pd.DataFrame) -> None:
    """Every CV fold trains strictly in the past of its validation rows.

    Guards against future->past leakage in model selection: each fold's
    training rows must all be chronologically earlier than its validation rows.
    """
    splits = models._time_series_splits(model_frame, n_splits=3)

    # Chronological rank of each row (0 = earliest) by (season, Date).
    chrono = model_frame.sort_values(["season", "Date"], kind="stable").index.to_numpy()
    rank = np.empty(len(model_frame), dtype=int)
    rank[chrono] = np.arange(len(model_frame))

    assert len(splits) >= 1
    for train_idx, test_idx in splits:
        assert rank[train_idx].max() < rank[test_idx].min()


def test_build_pipeline_fits_and_predicts_proba(model_frame: pd.DataFrame) -> None:
    """A logreg pipeline fits a feature frame and emits probabilities in [0, 1]."""
    x, y = _xy(model_frame)
    pipe = models.build_pipeline(
        numeric_features=dataset.numeric_feature_columns(model_frame),
        categorical_features=dataset.CATEGORICAL_FEATURES,
        estimator="logreg",
    )
    pipe.fit(x, y)
    proba = pipe.predict_proba(x)[:, 1]

    assert proba.shape == (len(model_frame),)
    assert np.all((proba >= 0.0) & (proba <= 1.0))


@pytest.mark.parametrize("estimator", ["logreg", "rf", "xgb"])
def test_build_pipeline_supports_each_estimator(
    model_frame: pd.DataFrame, estimator: str
) -> None:
    """Each supported estimator fits and produces valid probabilities."""
    if estimator == "xgb":
        _skip_unless_xgboost_runnable()
    x, y = _xy(model_frame)
    pipe = models.build_pipeline(
        numeric_features=dataset.numeric_feature_columns(model_frame),
        categorical_features=dataset.CATEGORICAL_FEATURES,
        estimator=estimator,
    )
    pipe.fit(x, y)
    proba = pipe.predict_proba(x)[:, 1]
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_build_pipeline_feature_selection_prunes_columns(
    model_frame: pd.DataFrame,
) -> None:
    """An in-pipeline selector reduces the feature set and still predicts."""
    from sklearn.feature_selection import SelectKBest, f_classif

    x, y = _xy(model_frame)
    pipe = models.build_pipeline(
        numeric_features=dataset.numeric_feature_columns(model_frame),
        categorical_features=dataset.CATEGORICAL_FEATURES,
        estimator="logreg",
        selection=SelectKBest(f_classif, k=4),
    )
    pipe.fit(x, y)

    assert pipe.named_steps["select"].get_support().sum() == 4
    proba = pipe.predict_proba(x)[:, 1]
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_train_returns_calibrated_model_that_learns(model_frame: pd.DataFrame) -> None:
    """train() tunes + calibrates a model whose probabilities beat chance."""
    from sklearn.metrics import roc_auc_score

    model = models.train(model_frame, estimator="logreg", cv=3)
    x, y = _xy(model_frame)
    proba = model.predict_proba(x)[:, 1]

    assert np.all((proba >= 0.0) & (proba <= 1.0))
    assert roc_auc_score(y, proba) > 0.6  # the target is learnable by design


def test_evaluate_returns_metric_dict(model_frame: pd.DataFrame) -> None:
    """evaluate() reports accuracy, log loss, ROC-AUC, and Brier score."""
    model = models.train(model_frame, estimator="logreg", cv=3)
    x, y = _xy(model_frame)
    metrics = models.evaluate(model, x, y)

    assert set(metrics) == {"accuracy", "log_loss", "roc_auc", "brier"}
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["roc_auc"] > 0.5
    assert metrics["brier"] >= 0.0


def test_save_load_model_round_trips_with_metadata(
    model_frame: pd.DataFrame, tmp_cache_dir: Path
) -> None:
    """A model + JSON metadata sidecar persist and reload identically."""
    model = models.train(model_frame, estimator="logreg", cv=3)
    x, _ = _xy(model_frame)
    before = model.predict_proba(x)[:, 1]

    path = models.save_model(
        model, "unit", metadata={"estimator": "logreg", "seasons": [2022, 2023]}
    )
    assert path.exists()

    loaded = models.load_model("unit")
    np.testing.assert_allclose(before, loaded.predict_proba(x)[:, 1])

    meta = models.load_metadata("unit")
    assert meta["estimator"] == "logreg"
    assert meta["seasons"] == [2022, 2023]
    assert "saved_at" in meta and "sklearn_version" in meta


def test_predict_win_prob_feeds_kelly_stake(model_frame: pd.DataFrame) -> None:
    """A single-game win probability is a float in [0, 1] that drives kelly_stake."""
    from majerus.wager import kelly_stake

    model = models.train(model_frame, estimator="logreg", cv=3)
    x, _ = _xy(model_frame)

    p_win = models.predict_win_prob(model, x.iloc[[0]])
    assert isinstance(p_win, float)
    assert 0.0 <= p_win <= 1.0

    stake = kelly_stake(p_win, odds=-110)  # closes scrape->features->model->bet
    assert stake >= 0.0


def test_compare_models_returns_metric_table(model_frame: pd.DataFrame) -> None:
    """compare_models cross-validates each estimator into a metric table."""
    table = models.compare_models(model_frame, estimators=("logreg", "rf"), cv=3)

    assert set(table.index) == {"logreg", "rf"}
    assert {"accuracy", "log_loss", "roc_auc", "brier"} <= set(table.columns)
    assert (table["roc_auc"] > 0.5).all()
