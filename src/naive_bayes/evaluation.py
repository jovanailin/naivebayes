"""Small evaluation helpers, so the model is never judged on its training rows."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd


def accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    """Share of correct predictions: mean(y_true == y_pred)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred have different shapes")
    return float(np.mean(y_true == y_pred))


def confusion_matrix(
    y_true: Sequence, y_pred: Sequence, labels: Sequence | None = None
) -> pd.DataFrame:
    """Counts with true classes in rows and predicted classes in columns."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if labels is None:
        labels = np.sort(pd.unique(np.concatenate([y_true, y_pred])))
    table = pd.crosstab(
        pd.Categorical(y_true, categories=labels),
        pd.Categorical(y_pred, categories=labels),
        dropna=False,
    )
    table.index.name, table.columns.name = "true", "predicted"
    return table


def stratified_kfold(
    y: Sequence, n_splits: int = 5, seed: int = 0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split row positions into `n_splits` folds that keep the class shares.

    The rows of every class are shuffled and dealt out to the folds one by
    one, like cards. Returns a list of (train_positions, test_positions).
    """
    y = np.asarray(y)
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(y), dtype=int)
    offset = 0
    for label in np.sort(pd.unique(y)):
        rows = rng.permutation(np.flatnonzero(y == label))
        # `offset` continues the dealing where the previous class stopped,
        # so the folds end up with the same size.
        fold_of[rows] = (np.arange(len(rows)) + offset) % n_splits
        offset += len(rows)
    positions = np.arange(len(y))
    return [(positions[fold_of != k], positions[fold_of == k]) for k in range(n_splits)]


def cross_val_predict(
    make_model: Callable[[], object],
    X: pd.DataFrame,
    y: Sequence,
    n_splits: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """Out-of-fold predictions: every row is predicted by a model that never saw it.

    `make_model` is called once per fold and must return a fresh object with
    `fit(X, y)` and `predict(X)`.
    """
    y = np.asarray(y)
    predictions = np.empty(len(y), dtype=object)
    for train, test in stratified_kfold(y, n_splits=n_splits, seed=seed):
        model = make_model()
        model.fit(X.iloc[train], y[train])
        predictions[test] = model.predict(X.iloc[test])
    return predictions
