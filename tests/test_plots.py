"""Tests for the model-inspection plots (smoke + returned values, headless)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from majerus import plots


@pytest.fixture
def fitted_clf(
    synthetic_binary: tuple[np.ndarray, np.ndarray],
) -> tuple[LogisticRegression, np.ndarray, np.ndarray]:
    x, y = synthetic_binary
    return LogisticRegression(max_iter=5000).fit(x, y), x, y


def test_confusion_matrix_plot_returns_row_normalized_matrix(
    fitted_clf: tuple[LogisticRegression, np.ndarray, np.ndarray],
) -> None:
    clf, x, y = fitted_clf
    fig, ax = plt.subplots()
    cm = plots.confusion_matrix_plot(
        y, clf.predict(x), fig, ax, classes=["Loss", "Win"]
    )
    plt.close(fig)
    assert cm.shape == (2, 2)
    np.testing.assert_allclose(cm.sum(axis=1), [1.0, 1.0], atol=1e-9)


def test_roc_curve_plot_returns_auc(
    fitted_clf: tuple[LogisticRegression, np.ndarray, np.ndarray],
) -> None:
    clf, x, y = fitted_clf
    fig, ax = plt.subplots()
    fpr, tpr, roc_auc = plots.roc_curve_plot(clf, x, y, fig, ax)
    plt.close(fig)
    assert len(fpr) == len(tpr)
    assert 0.5 < roc_auc <= 1.0  # synthetic target is learnable


def test_calibration_curve_plot_returns_points_in_unit_interval(
    fitted_clf: tuple[LogisticRegression, np.ndarray, np.ndarray],
) -> None:
    clf, x, y = fitted_clf
    fig, ax = plt.subplots()
    mean, pfrac = plots.calibration_curve_plot(clf, x, y, fig, ax, n_bins=5)
    plt.close(fig)
    assert len(mean) == len(pfrac)
    assert np.all((mean >= 0) & (mean <= 1))
    assert np.all((pfrac >= 0) & (pfrac <= 1))


def test_precision_recall_plot_returns_auc(
    fitted_clf: tuple[LogisticRegression, np.ndarray, np.ndarray],
) -> None:
    clf, x, y = fitted_clf
    fig, ax = plt.subplots()
    rec, prec, pr_auc = plots.precision_recall_plot(clf, x, y, fig, ax)
    plt.close(fig)
    assert len(rec) == len(prec)
    assert 0.0 <= pr_auc <= 1.0


def test_learning_curve_plot_returns_score_arrays(
    fitted_clf: tuple[LogisticRegression, np.ndarray, np.ndarray],
) -> None:
    clf, x, y = fitted_clf
    fig, ax = plt.subplots()
    sizes, train_scores, test_scores = plots.learning_curve_plot(
        clf, x, y, fig, ax, cv=3, train_sizes=np.linspace(0.3, 1.0, 3)
    )
    plt.close(fig)
    assert len(sizes) == 3
    assert train_scores.shape[0] == 3
    assert test_scores.shape[0] == 3


def test_annotate_heatmap_labels_every_cell() -> None:
    fig, ax = plt.subplots()
    data = np.array([[0.1, 0.9], [0.5, 0.3]])
    im = ax.imshow(data)
    texts = plots.annotate_heatmap(im, data=data)
    plt.close(fig)
    assert len(texts) == data.size


def test_classifier_scores_falls_back_to_decision_function() -> None:
    """Estimators without predict_proba use a min-max-scaled decision_function."""

    class _DecisionOnly:
        def decision_function(self, x: np.ndarray) -> np.ndarray:
            return np.arange(len(x), dtype=float)

    scores = plots._classifier_scores(_DecisionOnly(), np.zeros((5, 2)))
    assert scores.shape == (5,)
    assert scores.min() == 0.0 and scores.max() == 1.0
