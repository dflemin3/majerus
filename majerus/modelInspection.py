#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@author: David P. Fleming, 2022

This file contains routines for inspecting, analysis, and visualization of
trained models, e.g. regressors or classifiers.

"""

# Imports
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.utils.multiclass import unique_labels
from sklearn.calibration import calibration_curve
from sklearn.model_selection import learning_curve
from mpl_toolkits.axes_grid1 import make_axes_locatable
from itertools import product
import matplotlib
import seaborn as sns


__all__ = ["confusionMatrix", "rocCurve", "precisionRecall",
           "learningCurve", "annotateHeatmap"]


################################################################################
#
# Plotting functions
#
################################################################################


def confusionMatrix(yTrue, yPred, fig, ax, classes, normalize='true',
                    includeValues=True, valuesFormat=None, cmap="YlGn"):
    """
    Plots the confusion matrix for the classifier, given predictions
    Normalization can be applied by setting normalize=True.

    Based on function from
    https://scikit-learn.org/stable/auto_examples/model_selection/plot_confusion_matrix.html

    Parameters
    ----------
    yTrue : array
        Array of observations
    yPred : array
        Array of predictions
    fig : matplotlib.figure
        matplotlib figure object
    ax : matplotlib.axes
        matplotlib figure axis on which this is plotted
    classes : iterable
        Iterable of class names, e.g. ["Class 0", "Class 1", ...]
    normalize : str (optional)
        Whether or not to normalize confusion matrix values. Defaults
        to 'true' so fractions are displayed.
    includeValues : bool (optional)
            Includes values in confusion matrix. Defaults to True.
    valuesFormat : str (optional)
            Format specification for values in confusion matrix. Defaults to
            None and goes with the format specification is '.2g'
    cmap : str (optional)
        matplotlib colormap string. Defaults to YlGn.

    Returns
    -------
    cm : array
        confusion matrix
    """

    # Calculate confusion matrix using sklearn, figure out number of classes
    cm = confusion_matrix(yTrue, yPred, normalize=normalize)
    nClasses = cm.shape[0]

    # Plot cm
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)

    # Figure out max and min of colormap, initialize formatter
    cmapMin, cmapMax = im.cmap(0), im.cmap(256)
    text = None
    if includeValues:
        text = np.empty_like(cm, dtype=object)
        if valuesFormat is None:
            valuesFormat = '.2g'

        # Print text with appropriate color depending on background
        thresh = (cm.max() + cm.min()) / 2.0
        for i, j in product(range(nClasses), range(nClasses)):
            color = cmapMax if cm[i, j] < thresh else cmapMin
            text[i, j] = ax.text(j, i, format(cm[i, j], valuesFormat),
                                 ha="center", va="center",
                                 color=color)

    # Format figure
    cb = fig.colorbar(im, ax=ax)
    cb.outline.set_visible(False)
    ax.set(xticks=np.arange(nClasses),
           yticks=np.arange(nClasses),
           xticklabels=classes,
           yticklabels=classes,
           ylabel="True label",
           xlabel="Predicted label",
           ylim=(nClasses - 0.5, -0.5))
    sns.despine(ax=ax, bottom=True, left=True)

    # Rotate the tick labels and set their alignment.
    for tick in ax.get_xticklabels():
        tick.set_rotation(45)
        tick.set_ha("right")
        tick.set_rotation_mode("anchor")

    return cm
# end function


def rocCurve(clf, X, y, fig, ax, color="C2", plotLegend=True):
    """

    Plot the Receiver Operating Characteristic (ROC). From the sklearn docs:

    ROC curves typically feature true positive rate on the Y axis, and false
    positive rate on the X axis. This means that the top left corner of the plot
    is the “ideal” point - a false positive rate of zero, and a true positive
    rate of one. This is not very realistic, but it does mean that a larger area
    under the curve (AUC) is usually better.

    The “steepness” of ROC curves is also important, since it is ideal to
    maximize the true positive rate while minimizing the false positive rate.

    Based on function from
    https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html

    Parameters
    ----------
    clf : sklearn classifier object
        Trained sklearn classifier
    X : array
        validation set design matrix
    y : array
        validation set targets
    fig : matplotlib.figure
        matplotlib figure object
    ax : matplotlib.axes
        matplotlib figure axis on which this is plotted
    color : str (optional)
        Curve colors. Defaults to C2 (green)
    plotLegend : bool (optional)
        Whether or not to plot legend. Defaults to True.

    Returns
    -------
    fprs : array (nThresh)
        array of false positive rates, for each threshold, for each fold
    tprs : array (nThresh)
        array of true positive rates, for each threshold, for each fold
    rocAUC : float
        Area under the curve
    """

    # Predict class probabilities (using classifier-dependent method)
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X)[:, 1]
    else:
        probs = clf.decision_function(X)
        probs = (probs - probs.min()) / (probs.max() - probs.min())

    # Compute false and true positive rates for a range of classification
    # thresholds. Then compute the area under that curve
    fpr, tpr, thresholds = roc_curve(y, probs)
    rocAUC = auc(fpr, tpr)

    # Plot ROC curve
    label = r"ROC AUC = %0.3f" % rocAUC
    ax.plot(fpr, tpr, color=color, lw=3, label=label, zorder=2)

    # Plot ROC curve of random classifier for reference
    ax.plot([0, 1], [0, 1], ls="--", lw=2, color="k", zorder=1)

    # Format axis
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver operating characteristic (ROC)")
    sns.despine(ax=ax)
    if plotLegend:
        leg = ax.legend(loc="lower right", framealpha=0.2)

    return fpr, tpr, rocAUC
# end function


def calibrationCurve(clf, X, y, fig, ax, nBins=10, color="C2"):
    """
    Plot the binary classification calibration curve.

    Well calibrated classifiers are probabilistic classifiers for which the
    output of the predict_proba method can be directly interpreted as a
    confidence level. For instance a well calibrated (binary) classifier should
    classify the samples such that among the samples to which it gave a
    predict_proba value close to 0.8, approx. 80% actually belong to the
    positive class.

    For example, LogisticRegression returns well calibrated predictions as it
    directly optimizes log-loss. In contrast, the other methods return biased
    probabilities, with different biases per method.

    Based on function from
    https://scikit-learn.org/stable/auto_examples/calibration/plot_compare_calibration.html

    Parameters
    ----------
    clf : sklearn classifier object
        Trained sklearn classifier
    X : array
        validation set design matrix
    y : array
        validation set targets
    fig : matplotlib.figure
        matplotlib figure object
    ax : matplotlib.axes
        matplotlib figure axis on which this is plotted
    nBins : int (optional)
        Number of bins to use. Defaults to 10.
    color : str (optional)
        Curve colors. Defaults to C2 (green)

    Returns
    -------
    pFrac : array, shape (n_bins,) or smaller
        The true probability in each bin (fraction of positives)

    means : array, shape (n_bins,) or smaller
        The mean predicted probability in each bin by clf
    """

    # Predict class probabilities (using classifier-dependent method)
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X)[:, 1]
    else:  # use decision function
        probs = clf.decision_function(X)
        probs = (probs - probs.min()) / (probs.max() - probs.min())

    # Compute calibration curve
    pfrac, mean = calibration_curve(y, probs, n_bins=nBins)

    # Plot P-R curve
    ax.plot(mean, pfrac, "o-", color=color, lw=3, zorder=2)

    # Plot curve representing a perfectly calibrated classifier
    ax.plot([0, 1], [0, 1], "k", lw=2, ls="--", zorder=1)

    # Format
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    ax.set_xlabel("Mean predicted value")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration  (reliability)")
    sns.despine(ax=ax)

    return mean, pfrac
# end function


def precisionRecall(clf, X, y, fig, ax, color="C2", plotLegend=True):
    """
    Plot the precision-recall curve. From the sklearn docs:

    Precision-Recall is a useful measure of success of
    prediction when the classes are very imbalanced. In
    information retrieval, precision is a measure of result
    relevancy, while recall is a measure of how many truly
    relevant results are returned.

    The precision-recall curve shows the tradeoff between
    precision and recall for different threshold. A high
    area under the curve represents both high recall and
    high precision, where high precision relates to a low
    false positive rate, and high recall relates to a low
    false negative rate. High scores for both show that the
    classifier is returning accurate results (high precision),
    as well as returning a majority of all positive results
    (high recall).

    A system with high recall but low precision returns many
    results, but most of its predicted labels are incorrect
    when compared to the training labels. A system with high
    precision but low recall is just the opposite, returning
    very few results, but most of its predicted labels are correct
    when compared to the training labels. An ideal system with
    high precision and high recall will return many results,
    with all results labeled correctly.

    Based on function from
    https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html

    Parameters
    ----------
    clf : sklearn classifier object
        Train sklearn classifier
    X : array
        validation set design matrix
    y : array
        validation set targets
    fig : matplotlib.figure
        matplotlib figure object
    ax : matplotlib.axes
        matplotlib figure axis on which this is plotted
    color : str (optional)
        Curve colors. Defaults to C2 (green)
    plotLegend : bool (optional)
        Whether or not to plot legend. Defaults to True.

    Returns
    -------
    rec : array
        array of model predictive recall for various thresholds
    prec : array
        array of model predictive precision as a function of recall for various
        thresholds
    prAUC : float
        Area under the curve for each fold
    """

    # Predict class probabilities (using classifier-dependent method)
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X)[:, 1]
    else:  # use decision function
        probs = clf.decision_function(X)
        probs = (probs - probs.min()) / (probs.max() - probs.min())

    # Compute area under the curve (AUC)
    prec, rec, _ = precision_recall_curve(y, probs)
    prAUC = auc(rec, prec)

    # Plot P-R curve using all training data
    label = r"P-R AUC = %0.3f" % prAUC
    ax.plot(rec, prec, color=color, lw=3, label=label, zorder=2)

    # Plot random classifier - precision = fraction of 1 class, regardless of
    # recall assuming random classifier picks with prob of training set prior
    # class probabilities
    ax.axhline(np.mean(y), ls="--", lw=2, color="k", zorder=1)

    # Plot iso-f1 score curves
    f_scores = np.linspace(0.2, 0.8, num=4)
    lines = []
    labels = []
    for f_score in f_scores:
        x = np.linspace(0.01, 1)
        y = f_score * x / (2 * x - f_score)
        l, = ax.plot(x[y >= 0], y[y >= 0], color="C7", alpha=0.75, zorder=0)
        ax.annotate('f1={0:0.1f}'.format(f_score), xy=(0.85, y[45] - 0.075))

    # Format axis
    ax.set_xlim([-0.01, 1.0])
    ax.set_ylim([-0.01, 1.025])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall")
    sns.despine(ax=ax)
    if plotLegend:
        leg = ax.legend(loc="lower left", framealpha=0.2)

    return rec, prec, prAUC
# end function


def learningCurve(clf, X, y, fig, ax, ylim=None, cv=None,
                  n_jobs=None, trainSizes=np.linspace(.1, 1.0, 5),
                  scoring=None):
    """
    Generate a simple plot of the test and training learning curve.

    Parameters
    ----------
    clf : object type that implements the "fit" and "predict" methods
          An object of that type which is cloned for each validation.
    X : array-like, shape (n_samples, n_features)
        Training vector, where n_samples is the number of samples and
        n_features is the number of features.
    y : array-like, shape (n_samples) or (n_samples, n_features), optional
        Target relative to X for classification or regression;
        None for unsupervised learning.
    ylim : tuple, shape (ymin, ymax), optional
        Defines minimum and maximum yvalues plotted.
    cv : int, cross-validation generator or an iterable, optional
        Determines the cross-validation splitting strategy.
        Possible inputs for cv are:
          - None, to use the default 10-fold cross-validation,
          - integer, to specify the number of folds.
          - :term:`CV splitter`,
          - An iterable yielding (train, test) splits as arrays of indices.

        For integer/None inputs, if ``y`` is binary or multiclass,
        :class:`StratifiedKFold` used. If the estimator is not a classifier
        or if ``y`` is neither binary nor multiclass, :class:`KFold` is used.

        Refer :ref:`User Guide <cross_validation>` for the various
        cross-validators that can be used here.
    n_jobs : int or None, optional (default=None)
        Number of jobs to run in parallel.
        ``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.
        ``-1`` means using all processors. See :term:`Glossary <n_jobs>`
        for more details.
    train_sizes : array-like, shape (n_ticks,), dtype float or int
        Relative or absolute numbers of training examples that will be used to
        generate the learning curve. If the dtype is float, it is regarded as a
        fraction of the maximum size of the training set (that is determined
        by the selected validation method), i.e. it has to be within (0, 1].
        Otherwise it is interpreted as absolute sizes of the training sets.
        Note that for classification the number of samples usually have to
        be big enough to contain at least one sample from each class.
        (default: np.linspace(0.1, 1.0, 5))
    scoring : string, callable or None, optional, default: None
        A string (see model evaluation documentation) or a scorer callable
        object / function with signature scorer(estimator, X, y).
    """

    # Default to 10-fold statified cross validation
    if cv is None:
        cv = 10

    # Compute learning curve, summary stats
    trainSizes, trainScores, testScores = learning_curve(clf, X, y,
                                                         cv=cv, n_jobs=n_jobs,
                                                         train_sizes=trainSizes,
                                                         scoring=scoring)
    trainScoresMean = np.mean(trainScores, axis=1)
    trainScoresStd = np.std(trainScores, axis=1)
    testScoresMean = np.mean(testScores, axis=1)
    testScoresStd = np.std(testScores, axis=1)

    # Plot curve for each fold
    for ii in range(trainScores.shape[-1]):
        ax.plot(trainSizes, trainScores[:,ii], "-", color="C0", alpha=0.2)
        ax.plot(trainSizes, testScores[:,ii], "-", color="C1", alpha=0.2)

    # Plot mean values with 1 std error bars
    ax.errorbar(trainSizes, trainScoresMean, yerr=trainScoresStd, fmt='o-',
                color="C0", label="Training score")
    ax.errorbar(trainSizes, testScoresMean, yerr=testScoresStd, fmt='o-',
                color="C1", label="Cross-validation score")

    # Format figure
    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_xlabel("Training examples")
    ax.set_ylabel("Score")
    ax.legend(loc="best", framealpha=0)
    sns.despine(ax=ax)

    return trainSizes, trainScores, testScores
# end function


def annotateHeatmap(im, data=None, valfmt="{x:.2f}", fontsize=12,
                    textcolors=["black", "white"], threshold=None, **textkw):
    """
    A function to annotate a heatmap taken from
    https://matplotlib.org/gallery/images_contours_and_fields/
    image_annotated_heatmap.html#sphx-glr-gallery-images-contours-and-fields-
    image-annotated-heatmap-py

    Parameters
    ----------
    im : AxesImage
        image to be labeled.
    data : array (optional)
        Data used to annotate.  If None, the image's data is used.
    valfmt : str (optional)
        The format of the annotations inside the heatmap.  This should either
        use the string format method, e.g. "$ {x:.2f}", or be a
        `matplotlib.ticker.Formatter`.
    textcolors : iterable (optional)
        A list or array of two color specifications.  The first is used for
        values below a threshold, the second for those above.
    threshold : float (optional)
        Value in data units according to which the colors from textcolors are
        applied.  If None (the default) uses the middle of the colormap as
        separation.
    kwargs : dict (optional)
        All other arguments are forwarded to each call to 'text' used to create
        the text labels.

    Returns
    -------
    text : iterable
        Iterable of str
    """

    # Extract data if specified and in the right format
    if not isinstance(data, (list, np.ndarray)):
        data = im.get_array()

    # Normalize the threshold to the images color range.
    if threshold is not None:
        threshold = im.norm(threshold)
    else:
        threshold = im.norm(data.max())/2.

    # Set default alignment to center, but allow it to be
    # overwritten by textkw.
    kw = dict(horizontalalignment="center",
              verticalalignment="center",
              fontsize=fontsize)
    kw.update(textkw)

    # Get the formatter in case a string is supplied
    if isinstance(valfmt, str):
        valfmt = matplotlib.ticker.StrMethodFormatter(valfmt)

    # Loop over the data and create a `Text` for each "pixel".
    # Change the text's color depending on the data.
    texts = []
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            kw.update(color=textcolors[int(im.norm(data[i, j]) > threshold)])
            text = im.axes.text(j+0.5, i+0.5, valfmt(data[i, j], None), **kw)
            texts.append(text)

    return texts
# end function
