"""Plots for inspecting trained classifiers.

Confusion matrix, ROC, precision-recall, calibration, and learning-curve
helpers, plus an ``annotate_heatmap`` utility. Each plotting function takes
the destination ``fig`` / ``ax`` so callers can compose multi-panel figures.
"""

from __future__ import annotations

from itertools import product

import matplotlib
import numpy as np
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import learning_curve

__all__ = [
    "annotate_heatmap",
    "calibration_curve_plot",
    "confusion_matrix_plot",
    "learning_curve_plot",
    "precision_recall_plot",
    "roc_curve_plot",
]


def confusion_matrix_plot(
    y_true,
    y_pred,
    fig,
    ax,
    classes,
    normalize: str | None = "true",
    include_values: bool = True,
    values_format: str | None = None,
    cmap: str = "YlGn",
):
    """Plot a confusion matrix for a classifier.

    Adapted from the sklearn example
    ``plot_confusion_matrix.html``.

    Args:
        y_true: Array of true labels.
        y_pred: Array of predicted labels.
        fig: Matplotlib figure to render into.
        ax: Matplotlib axis on which to draw.
        classes: Iterable of class names, e.g. ``["Class 0", "Class 1"]``.
        normalize: Passed through to :func:`sklearn.metrics.confusion_matrix`;
            defaults to ``"true"`` (row-normalized fractions).
        include_values: Annotate each cell with its numeric value.
        values_format: Format spec for the annotation; defaults to ``".2g"``.
        cmap: Matplotlib colormap name.

    Returns:
        The (optionally normalized) confusion matrix as an ndarray.
    """
    cm = confusion_matrix(y_true, y_pred, normalize=normalize)
    n_classes = cm.shape[0]

    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)

    cmap_min, cmap_max = im.cmap(0), im.cmap(256)
    if include_values:
        text = np.empty_like(cm, dtype=object)
        if values_format is None:
            values_format = ".2g"
        thresh = (cm.max() + cm.min()) / 2.0
        for i, j in product(range(n_classes), range(n_classes)):
            color = cmap_max if cm[i, j] < thresh else cmap_min
            text[i, j] = ax.text(
                j,
                i,
                format(cm[i, j], values_format),
                ha="center",
                va="center",
                color=color,
            )

    cb = fig.colorbar(im, ax=ax)
    cb.outline.set_visible(False)
    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True label",
        xlabel="Predicted label",
        ylim=(n_classes - 0.5, -0.5),
    )
    sns.despine(ax=ax, bottom=True, left=True)

    for tick in ax.get_xticklabels():
        tick.set_rotation(45)
        tick.set_ha("right")
        tick.set_rotation_mode("anchor")

    return cm


def _classifier_scores(clf, X) -> np.ndarray:
    """Return positive-class scores in [0, 1]."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    scores = clf.decision_function(X)
    return (scores - scores.min()) / (scores.max() - scores.min())


def roc_curve_plot(clf, X, y, fig, ax, color: str = "C2", plot_legend: bool = True):
    """Plot the ROC curve for a binary classifier.

    Args:
        clf: Trained sklearn classifier.
        X: Validation-set design matrix.
        y: Validation-set targets.
        fig: Matplotlib figure (unused, kept for signature consistency).
        ax: Matplotlib axis on which to draw.
        color: Line color.
        plot_legend: Render the AUC legend.

    Returns:
        ``(fpr, tpr, roc_auc)``.
    """
    del fig
    probs = _classifier_scores(clf, X)
    fpr, tpr, _ = roc_curve(y, probs)
    roc_auc = auc(fpr, tpr)

    ax.plot(fpr, tpr, color=color, lw=3, label=f"ROC AUC = {roc_auc:0.3f}", zorder=2)
    ax.plot([0, 1], [0, 1], ls="--", lw=2, color="k", zorder=1)

    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver operating characteristic (ROC)")
    sns.despine(ax=ax)
    if plot_legend:
        ax.legend(loc="lower right", framealpha=0.2)

    return fpr, tpr, roc_auc


def calibration_curve_plot(clf, X, y, fig, ax, n_bins: int = 10, color: str = "C2"):
    """Plot a reliability (calibration) curve for a binary classifier.

    Args:
        clf: Trained sklearn classifier.
        X: Validation-set design matrix.
        y: Validation-set targets.
        fig: Matplotlib figure (unused, kept for signature consistency).
        ax: Matplotlib axis on which to draw.
        n_bins: Number of bins to use.
        color: Line color.

    Returns:
        ``(mean_predicted_value, fraction_of_positives)``.
    """
    del fig
    probs = _classifier_scores(clf, X)
    pfrac, mean = calibration_curve(y, probs, n_bins=n_bins)

    ax.plot(mean, pfrac, "o-", color=color, lw=3, zorder=2)
    ax.plot([0, 1], [0, 1], "k", lw=2, ls="--", zorder=1)

    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    ax.set_xlabel("Mean predicted value")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration  (reliability)")
    sns.despine(ax=ax)

    return mean, pfrac


def precision_recall_plot(
    clf, X, y, fig, ax, color: str = "C2", plot_legend: bool = True
):
    """Plot a precision-recall curve for a binary classifier.

    Args:
        clf: Trained sklearn classifier.
        X: Validation-set design matrix.
        y: Validation-set targets.
        fig: Matplotlib figure (unused, kept for signature consistency).
        ax: Matplotlib axis on which to draw.
        color: Line color.
        plot_legend: Render the AUC legend.

    Returns:
        ``(recall, precision, pr_auc)``.
    """
    del fig
    probs = _classifier_scores(clf, X)
    prec, rec, _ = precision_recall_curve(y, probs)
    pr_auc = auc(rec, prec)

    ax.plot(rec, prec, color=color, lw=3, label=f"P-R AUC = {pr_auc:0.3f}", zorder=2)
    ax.axhline(np.mean(y), ls="--", lw=2, color="k", zorder=1)

    # Iso-F1 contours.
    f_scores = np.linspace(0.2, 0.8, num=4)
    for f_score in f_scores:
        x = np.linspace(0.01, 1)
        y_curve = f_score * x / (2 * x - f_score)
        ax.plot(
            x[y_curve >= 0], y_curve[y_curve >= 0], color="C7", alpha=0.75, zorder=0
        )
        ax.annotate(f"f1={f_score:0.1f}", xy=(0.85, y_curve[45] - 0.075))

    ax.set_xlim([-0.01, 1.0])
    ax.set_ylim([-0.01, 1.025])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall")
    sns.despine(ax=ax)
    if plot_legend:
        ax.legend(loc="lower left", framealpha=0.2)

    return rec, prec, pr_auc


_DEFAULT_TRAIN_SIZES = np.linspace(0.1, 1.0, 5)


def learning_curve_plot(
    clf,
    X,
    y,
    fig,
    ax,
    ylim: tuple[float, float] | None = None,
    cv=None,
    n_jobs: int | None = None,
    train_sizes=None,
    scoring: str | None = None,
):
    """Plot a learning curve for ``clf`` on ``(X, y)``.

    Args:
        clf: Sklearn-compatible estimator.
        X: Training design matrix.
        y: Training targets.
        fig: Matplotlib figure (unused, kept for signature consistency).
        ax: Matplotlib axis on which to draw.
        ylim: ``(ymin, ymax)`` for the y-axis.
        cv: Cross-validation splitter or fold count. Defaults to 10.
        n_jobs: Parallel workers for sklearn ``learning_curve``.
        train_sizes: Train-set sizes to evaluate. Defaults to
            ``np.linspace(0.1, 1.0, 5)``.
        scoring: Scoring metric name or callable.

    Returns:
        ``(train_sizes, train_scores, test_scores)`` as returned by
        :func:`sklearn.model_selection.learning_curve`.
    """
    del fig
    if cv is None:
        cv = 10
    if train_sizes is None:
        train_sizes = _DEFAULT_TRAIN_SIZES

    train_sizes, train_scores, test_scores = learning_curve(
        clf,
        X,
        y,
        cv=cv,
        n_jobs=n_jobs,
        train_sizes=train_sizes,
        scoring=scoring,
    )
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    for ii in range(train_scores.shape[-1]):
        ax.plot(train_sizes, train_scores[:, ii], "-", color="C0", alpha=0.2)
        ax.plot(train_sizes, test_scores[:, ii], "-", color="C1", alpha=0.2)

    ax.errorbar(
        train_sizes,
        train_mean,
        yerr=train_std,
        fmt="o-",
        color="C0",
        label="Training score",
    )
    ax.errorbar(
        train_sizes,
        test_mean,
        yerr=test_std,
        fmt="o-",
        color="C1",
        label="Cross-validation score",
    )

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_xlabel("Training examples")
    ax.set_ylabel("Score")
    ax.legend(loc="best", framealpha=0)
    sns.despine(ax=ax)

    return train_sizes, train_scores, test_scores


def annotate_heatmap(
    im,
    data=None,
    valfmt: str = "{x:.2f}",
    fontsize: int = 12,
    textcolors: tuple[str, str] = ("black", "white"),
    threshold: float | None = None,
    **textkw,
):
    """Annotate each cell of a heatmap with its numeric value.

    Adapted from the matplotlib example
    ``image_annotated_heatmap.html``.

    Args:
        im: ``AxesImage`` to label.
        data: Data used for annotation; defaults to ``im.get_array()``.
        valfmt: Format spec (``str.format``) or :class:`matplotlib.ticker.Formatter`.
        fontsize: Annotation font size.
        textcolors: Two colors; first for cells below the threshold, second
            for cells above.
        threshold: Value separating the two text colors. Defaults to the
            midpoint of the image's color range.
        **textkw: Forwarded to each ``ax.text`` call.

    Returns:
        List of ``Text`` objects, one per annotated cell.
    """
    if not isinstance(data, (list, np.ndarray)):
        data = im.get_array()

    threshold = (
        im.norm(threshold) if threshold is not None else im.norm(data.max()) / 2.0
    )

    kw = dict(
        horizontalalignment="center", verticalalignment="center", fontsize=fontsize
    )
    kw.update(textkw)

    if isinstance(valfmt, str):
        valfmt = matplotlib.ticker.StrMethodFormatter(valfmt)

    texts = []
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            kw.update(color=textcolors[int(im.norm(data[i, j]) > threshold)])
            text = im.axes.text(j + 0.5, i + 0.5, valfmt(data[i, j], None), **kw)
            texts.append(text)

    return texts
