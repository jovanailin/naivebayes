"""scikit-learn as a reference. It is used here only, never inside the package.

scikit-learn has no single estimator for mixed columns, so the reference for
the full model is built from CategoricalNB and GaussianNB:

    log P(c, x) = jll_categorical + jll_gaussian - log P(c)

(both parts contain the prior, so one copy is subtracted).
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.preprocessing import OrdinalEncoder

from naive_bayes import NaiveBayes, accuracy, confusion_matrix, cross_val_predict, stratified_kfold

CAT = ["Sex", "BP", "Cholesterol"]
NUM = ["Age", "Na", "K"]


def sklearn_log_proba(train: pd.DataFrame, test: pd.DataFrame, alpha: float = 1.0):
    y = train["Drug"]
    enc = OrdinalEncoder().fit(train[CAT])
    cat = CategoricalNB(alpha=alpha).fit(enc.transform(train[CAT]).astype(int), y)
    gau = GaussianNB().fit(train[NUM].to_numpy(), y)
    jll = (
        cat.predict_joint_log_proba(enc.transform(test[CAT]).astype(int))
        + gau.predict_joint_log_proba(test[NUM].to_numpy())
        - cat.class_log_prior_
    )
    m = jll.max(axis=1, keepdims=True)
    log_proba = jll - (m + np.log(np.exp(jll - m).sum(axis=1, keepdims=True)))
    return cat.classes_, log_proba


def test_categorical_part_matches_categoricalnb(drug):
    y = drug["Drug"]
    enc = OrdinalEncoder().fit(drug[CAT])
    for alpha in (1.0, 0.5, 0.01):
        ref = CategoricalNB(alpha=alpha).fit(enc.transform(drug[CAT]).astype(int), y)
        mine = NaiveBayes(alpha=alpha).fit(drug[CAT], y)
        assert list(mine.classes_) == list(ref.classes_)
        np.testing.assert_allclose(
            mine.predict_proba(drug[CAT]),
            ref.predict_proba(enc.transform(drug[CAT]).astype(int)),
            rtol=1e-10,
            atol=1e-12,
        )


def test_gaussian_part_matches_gaussiannb(drug):
    y = drug["Drug"]
    ref = GaussianNB().fit(drug[NUM].to_numpy(), y)
    mine = NaiveBayes().fit(drug[NUM], y)
    np.testing.assert_allclose(mine.theta_.to_numpy(), ref.theta_, rtol=1e-12)
    np.testing.assert_allclose(mine.var_.to_numpy(), ref.var_, rtol=1e-10)
    assert mine.epsilon_ == pytest.approx(ref.epsilon_)
    np.testing.assert_allclose(
        mine.predict_proba(drug[NUM]), ref.predict_proba(drug[NUM].to_numpy()), rtol=1e-8, atol=1e-12
    )


def test_mixed_model_matches_combined_reference(drug):
    mine = NaiveBayes().fit(drug.drop(columns="Drug"), drug["Drug"])
    classes, ref = sklearn_log_proba(drug, drug)
    assert list(mine.classes_) == list(classes)
    np.testing.assert_allclose(
        mine.predict_log_proba(drug.drop(columns="Drug")).to_numpy(), ref, rtol=1e-8, atol=1e-8
    )


def test_out_of_fold_predictions_match_reference(drug):
    X, y = drug.drop(columns="Drug"), drug["Drug"].to_numpy()
    mine = cross_val_predict(NaiveBayes, X, y, n_splits=5, seed=0)
    ref = np.empty(len(y), dtype=object)
    for train, test in stratified_kfold(y, n_splits=5, seed=0):
        classes, log_proba = sklearn_log_proba(drug.iloc[train], drug.iloc[test])
        ref[test] = classes[log_proba.argmax(axis=1)]
    assert (mine == ref).all()
    # clearly better than always answering the most common drug (91 / 200)
    assert accuracy(y, mine) > 0.7


def test_priors_match_gaussiannb(drug):
    y = drug["Drug"]
    classes = np.sort(y.unique())
    ref = GaussianNB(priors=np.full(5, 0.2)).fit(drug[NUM].to_numpy(), y)
    mine = NaiveBayes(priors=dict.fromkeys(classes, 0.2)).fit(drug[NUM], y)
    np.testing.assert_allclose(
        mine.predict_proba(drug[NUM]), ref.predict_proba(drug[NUM].to_numpy()), rtol=1e-8, atol=1e-12
    )


def test_evaluation_helpers(drug):
    from sklearn.metrics import accuracy_score
    from sklearn.metrics import confusion_matrix as sk_cm

    y = drug["Drug"].to_numpy()
    pred = NaiveBayes().fit(drug.drop(columns="Drug"), y).predict(drug.drop(columns="Drug"))
    assert accuracy(y, pred) == pytest.approx(accuracy_score(y, pred))
    np.testing.assert_array_equal(confusion_matrix(y, pred).to_numpy(), sk_cm(y, pred))

    folds = stratified_kfold(y, n_splits=5, seed=3)
    tests = np.concatenate([test for _, test in folds])
    assert sorted(tests) == list(range(len(y)))  # every row is tested exactly once
    for train, test in folds:
        assert len(np.intersect1d(train, test)) == 0
        assert len(test) == 40
        # class shares are kept: drugY is 91 of 200, so 18 or 19 of 40
        assert (y[test] == "drugY").sum() in (18, 19)
