"""Hand-checkable cases for the from-scratch Naive Bayes."""

import numpy as np
import pandas as pd
import pytest

from naive_bayes import NaiveBayes, gaussian_log_pdf, log_sum_exp


@pytest.fixture
def weather() -> tuple[pd.DataFrame, pd.Series]:
    # 6 rows, 2 classes: yes x 4, no x 2.
    X = pd.DataFrame(
        {
            "outlook": ["sunny", "sunny", "rain", "rain", "sunny", "rain"],
            "windy": ["no", "yes", "no", "no", "yes", "yes"],
        }
    )
    y = pd.Series(["yes", "yes", "yes", "yes", "no", "no"])
    return X, y


def test_priors_are_class_frequencies(weather):
    X, y = weather
    nb = NaiveBayes().fit(X, y)
    assert list(nb.classes_) == ["no", "yes"]
    np.testing.assert_allclose(np.exp(nb.class_log_prior_), [2 / 6, 4 / 6])


def test_laplace_smoothing_by_hand(weather):
    X, y = weather
    nb = NaiveBayes(alpha=1.0).fit(X, y)
    p = np.exp(nb.category_log_prob_["outlook"])
    # yes: sunny 2, rain 2 of 4  -> (2 + 1) / (4 + 2) = 0.5
    # no : sunny 1, rain 1 of 2  -> (1 + 1) / (2 + 2) = 0.5
    assert p.loc["sunny", "yes"] == pytest.approx(0.5)
    assert p.loc["sunny", "no"] == pytest.approx(0.5)
    p = np.exp(nb.category_log_prob_["windy"])
    # yes: windy=yes 1 of 4 -> (1 + 1) / (4 + 2) = 1/3
    # no : windy=yes 2 of 2 -> (2 + 1) / (2 + 2) = 3/4, windy=no 0 of 2 -> 1/4
    assert p.loc["yes", "yes"] == pytest.approx(1 / 3)
    assert p.loc["yes", "no"] == pytest.approx(3 / 4)
    assert p.loc["no", "no"] == pytest.approx(1 / 4)
    # every column is a probability distribution
    np.testing.assert_allclose(p.sum(axis=0), 1.0)


def test_posterior_by_hand(weather):
    X, y = weather
    nb = NaiveBayes(alpha=1.0).fit(X, y)
    row = pd.DataFrame({"outlook": ["sunny"], "windy": ["yes"]})
    joint_yes = (4 / 6) * 0.5 * (1 / 3)
    joint_no = (2 / 6) * 0.5 * (3 / 4)
    proba = nb.predict_proba(row).iloc[0]
    assert proba["yes"] == pytest.approx(joint_yes / (joint_yes + joint_no))
    assert proba["no"] == pytest.approx(joint_no / (joint_yes + joint_no))
    assert nb.predict(row)[0] == "no"


def test_without_smoothing_a_zero_count_rules_the_class_out(weather):
    X, y = weather
    nb = NaiveBayes(alpha=0.0).fit(X, y)
    row = pd.DataFrame({"outlook": ["rain"], "windy": ["no"]})
    proba = nb.predict_proba(row).iloc[0]
    # class "no" was never seen with windy = "no": probability exactly 0
    assert proba["no"] == 0.0
    assert proba["yes"] == pytest.approx(1.0)


def test_unseen_category_is_skipped(weather):
    X, y = weather
    nb = NaiveBayes().fit(X, y)
    seen = nb.predict_proba(pd.DataFrame({"outlook": ["snow"], "windy": ["yes"]})).iloc[0]
    # Only the prior and `windy` count: 4/6 * 1/3 against 2/6 * 3/4.
    a, b = (4 / 6) * (1 / 3), (2 / 6) * (3 / 4)
    assert seen["yes"] == pytest.approx(a / (a + b))
    # A row where every value is new falls back to the priors.
    new = nb.predict_proba(pd.DataFrame({"outlook": ["snow"], "windy": ["maybe"]})).iloc[0]
    np.testing.assert_allclose(new[["no", "yes"]], [2 / 6, 4 / 6])


def test_gaussian_parameters_and_density_by_hand():
    X = pd.DataFrame({"x": [1.0, 3.0, 10.0, 14.0]})
    y = ["a", "a", "b", "b"]
    nb = NaiveBayes(var_smoothing=0.0).fit(X, y)
    np.testing.assert_allclose(nb.theta_["x"], [2.0, 12.0])
    np.testing.assert_allclose(nb.var_["x"], [1.0, 4.0])  # variance with 1/N_c
    # log N(2; 2, 1) = -0.5 * log(2 pi)
    assert gaussian_log_pdf(2.0, 2.0, 1.0) == pytest.approx(-0.5 * np.log(2 * np.pi))
    # x = 2: joint_a = 0.5 * N(2; 2, 1), joint_b = 0.5 * N(2; 12, 4)
    ja = 0.5 * np.exp(-0.0) / np.sqrt(2 * np.pi * 1.0)
    jb = 0.5 * np.exp(-(10.0**2) / 8.0) / np.sqrt(2 * np.pi * 4.0)
    proba = nb.predict_proba(pd.DataFrame({"x": [2.0]})).iloc[0]
    assert proba["a"] == pytest.approx(ja / (ja + jb))
    assert list(nb.predict(pd.DataFrame({"x": [2.0, 11.0]}))) == ["a", "b"]


def test_zero_variance_needs_smoothing():
    X = pd.DataFrame({"x": [1.0, 1.0, 5.0, 7.0]})
    y = ["a", "a", "b", "b"]
    with pytest.raises(ValueError, match="zero variance"):
        NaiveBayes(var_smoothing=0.0).fit(X, y)
    nb = NaiveBayes(var_smoothing=1e-9).fit(X, y)
    assert (nb.var_["x"] > 0).all()
    assert np.isfinite(nb.predict_log_proba(X).to_numpy()).all()


def test_column_types_are_detected_and_can_be_overridden():
    X = pd.DataFrame({"code": [1, 2, 1, 2, 1, 2], "size": [0.1, 0.4, 0.2, 0.9, 0.8, 0.7],
                      "colour": list("rgrgbb")})
    y = list("aabbab")
    nb = NaiveBayes().fit(X, y)
    assert nb.categorical_ == ["colour"] and nb.numerical_ == ["code", "size"]
    nb = NaiveBayes(categorical=["code", "colour"]).fit(X, y)
    assert nb.categorical_ == ["code", "colour"] and nb.numerical_ == ["size"]
    with pytest.raises(ValueError):
        NaiveBayes(categorical=["nope"]).fit(X, y)


def test_custom_priors(weather):
    X, y = weather
    nb = NaiveBayes(priors={"yes": 0.5, "no": 0.5}).fit(X, y)
    np.testing.assert_allclose(np.exp(nb.class_log_prior_), [0.5, 0.5])
    with pytest.raises(ValueError):
        NaiveBayes(priors={"yes": 0.9, "no": 0.5}).fit(X, y)
    with pytest.raises(ValueError):
        NaiveBayes(priors={"yes": 1.0}).fit(X, y)


def test_log_sum_exp_survives_where_exp_underflows():
    a = np.array([-1000.0, -1001.0])
    assert np.exp(a).sum() == 0.0  # the naive way loses everything
    assert log_sum_exp(a) == pytest.approx(-1000.0 + np.log(1 + np.exp(-1.0)))


def test_many_features_do_not_underflow():
    # 400 columns with 20 values each: every factor is about 1/20, so the
    # product is around 20^-400, far below the smallest float (about 1e-308).
    rng = np.random.default_rng(0)
    y = np.repeat(["a", "b"], 50)
    X = pd.DataFrame(
        {f"f{i}": rng.integers(0, 20, size=100).astype(str) for i in range(400)}
    )
    X["num"] = rng.normal(size=100)
    nb = NaiveBayes().fit(X, y)
    jll = nb.joint_log_likelihood(X)
    assert (np.exp(jll.to_numpy()) == 0.0).all()
    proba = nb.predict_proba(X)
    assert np.isfinite(proba.to_numpy()).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_input_validation(weather):
    X, y = weather
    with pytest.raises(RuntimeError):
        NaiveBayes().predict(X)
    with pytest.raises(ValueError):
        NaiveBayes().fit(X, y[:3])
    with pytest.raises(ValueError):
        NaiveBayes(alpha=-1)
    nb = NaiveBayes().fit(X, y)
    with pytest.raises(ValueError, match="missing columns"):
        nb.predict(X[["outlook"]])
    with pytest.raises(ValueError, match="missing values"):
        NaiveBayes().fit(X.assign(t=[1.0, np.nan, 2, 3, 4, 5]), y)


def test_row_order_and_index_do_not_matter(drug):
    X, y = drug.drop(columns="Drug"), drug["Drug"]
    nb = NaiveBayes().fit(X, y)
    shuffled = drug.sample(frac=1.0, random_state=1)
    nb2 = NaiveBayes().fit(shuffled.drop(columns="Drug"), shuffled["Drug"])
    np.testing.assert_allclose(nb.predict_proba(X), nb2.predict_proba(X))
    np.testing.assert_allclose(nb.predict_proba(X).sum(axis=1), 1.0)
