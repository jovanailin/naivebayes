"""Naive Bayes for a table that mixes categorical and numerical columns.

The model
---------
Bayes' theorem with the "naive" assumption that features are independent
once the class is known:

    P(c | x)  is proportional to  P(c) * P(x_1 | c) * ... * P(x_d | c)

Every factor is estimated from the training data:

    prior                P(c)       = N_c / N
    categorical feature  P(x_j=v|c) = (count(v, c) + alpha) / (N_c + alpha * K_j)
    numerical feature    P(x_j | c) = Normal(x_j; mean_jc, var_jc)

N_c is the number of training rows of class c, K_j the number of distinct
values of feature j, and alpha the Laplace smoothing constant.

All the work is done with logarithms, so the product becomes a sum:

    log P(c, x) = log P(c) + sum_j log P(x_j | c)

and the posterior is obtained by subtracting log sum_c exp(log P(c, x)).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def log_sum_exp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    """log(sum(exp(a))) along `axis`, computed without overflow or underflow.

    Uses the identity  log sum_i exp(a_i) = m + log sum_i exp(a_i - m)
    with m = max_i a_i, so the largest term becomes exp(0) = 1.
    """
    a = np.asarray(a, dtype=float)
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def gaussian_log_pdf(x: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Log density of a normal distribution.

    log N(x; mean, var) = -0.5 * log(2 * pi * var) - (x - mean)^2 / (2 * var)
    """
    return -0.5 * np.log(2.0 * np.pi * var) - (x - mean) ** 2 / (2.0 * var)


class NaiveBayes:
    """Naive Bayes classifier for mixed categorical and numerical features.

    Parameters
    ----------
    alpha
        Laplace smoothing for categorical features. Each (value, class) count
        gets `alpha` added, so a value never seen with a class does not get
        probability zero. alpha = 0 gives the plain relative frequencies.
    var_smoothing
        Numerical features: `var_smoothing * (largest feature variance)` is
        added to every per-class variance. It keeps the variance positive when
        a class has a single row or a constant value. Same rule as
        scikit-learn's GaussianNB.
    priors
        Optional class priors, as a mapping {class: probability}. They must
        sum to 1. By default the priors are the class frequencies N_c / N.
    categorical
        Names of the columns to treat as categorical. By default a column is
        numerical if its dtype is numeric (bool excluded) and categorical
        otherwise. Use this for integer codes that are really categories.

    Attributes (after `fit`)
    ------------------------
    classes_            : class labels, sorted
    class_count_        : Series, N_c per class
    class_log_prior_    : Series, log P(c)
    categorical_        : names of the categorical features
    numerical_          : names of the numerical features
    category_count_     : {feature: DataFrame of raw counts, values x classes}
    category_log_prob_  : {feature: DataFrame of log P(value | class)}
    theta_              : DataFrame of per-class means, classes x numerical features
    var_                : DataFrame of per-class variances (smoothing included)
    epsilon_            : the amount that was added to every variance
    """

    def __init__(
        self,
        alpha: float = 1.0,
        var_smoothing: float = 1e-9,
        priors: Mapping[object, float] | None = None,
        categorical: Sequence[str] | None = None,
    ) -> None:
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        if var_smoothing < 0:
            raise ValueError("var_smoothing must be >= 0")
        self.alpha = alpha
        self.var_smoothing = var_smoothing
        self.priors = priors
        self.categorical = categorical

    # ------------------------------------------------------------------ fit

    def fit(self, X: pd.DataFrame, y: Sequence | pd.Series) -> "NaiveBayes":
        """Estimate priors, category probabilities, means and variances."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        X = X.reset_index(drop=True)
        y = pd.Series(np.asarray(y), name="class")
        if len(X) != len(y):
            raise ValueError("X and y have different lengths")
        if len(X) == 0:
            raise ValueError("cannot fit on an empty table")
        if X.isna().any().any() or y.isna().any():
            raise ValueError("missing values are not supported; impute or drop them first")

        self.feature_names_ = list(X.columns)
        self.categorical_, self.numerical_ = self._split_columns(X)

        self.classes_ = np.sort(y.unique())
        self.class_count_ = y.value_counts().reindex(self.classes_).astype(float)
        self.class_log_prior_ = self._log_priors()

        # Categorical features: one table of counts per feature.
        self.category_count_: dict[str, pd.DataFrame] = {}
        self.category_log_prob_: dict[str, pd.DataFrame] = {}
        for name in self.categorical_:
            counts = pd.crosstab(X[name], y).reindex(columns=self.classes_, fill_value=0)
            counts = counts.astype(float)
            n_values = len(counts.index)
            smoothed = (counts + self.alpha) / (self.class_count_ + self.alpha * n_values)
            with np.errstate(divide="ignore"):
                self.category_log_prob_[name] = np.log(smoothed)
            self.category_count_[name] = counts

        # Numerical features: mean and variance per class (variance with 1/N_c).
        num = X[self.numerical_].astype(float)
        grouped = num.groupby(y.values)
        self.theta_ = grouped.mean().reindex(self.classes_)
        var = grouped.var(ddof=0).reindex(self.classes_)
        self.epsilon_ = (
            self.var_smoothing * float(num.var(ddof=0).max()) if self.numerical_ else 0.0
        )
        self.var_ = var + self.epsilon_
        if self.numerical_ and (self.var_.to_numpy() <= 0).any():
            raise ValueError(
                "a numerical feature has zero variance inside a class; "
                "use var_smoothing > 0 or treat the feature as categorical"
            )
        return self

    def _split_columns(self, X: pd.DataFrame) -> tuple[list[str], list[str]]:
        if self.categorical is not None:
            unknown = [c for c in self.categorical if c not in X.columns]
            if unknown:
                raise ValueError(f"categorical columns not in X: {unknown}")
            cat = [c for c in X.columns if c in set(self.categorical)]
        else:
            cat = [
                c
                for c in X.columns
                if pd.api.types.is_bool_dtype(X[c]) or not pd.api.types.is_numeric_dtype(X[c])
            ]
        num = [c for c in X.columns if c not in cat]
        not_numeric = [c for c in num if not pd.api.types.is_numeric_dtype(X[c])]
        if not_numeric:
            raise ValueError(f"columns {not_numeric} are not numeric; list them in `categorical`")
        return cat, num

    def _log_priors(self) -> pd.Series:
        if self.priors is None:
            return np.log(self.class_count_ / self.class_count_.sum())
        missing = [c for c in self.classes_ if c not in self.priors]
        if missing or len(self.priors) != len(self.classes_):
            raise ValueError("priors must have exactly one entry per class")
        p = pd.Series({c: float(self.priors[c]) for c in self.classes_})
        if (p < 0).any() or not np.isclose(p.sum(), 1.0):
            raise ValueError("priors must be non-negative and sum to 1")
        with np.errstate(divide="ignore"):
            return np.log(p)

    # -------------------------------------------------------------- predict

    def joint_log_likelihood(self, X: pd.DataFrame) -> pd.DataFrame:
        """log P(c) + sum_j log P(x_j | c) for every row and class.

        A categorical value that never appeared in training carries no
        information about the class, so that feature is skipped for that row
        (it adds 0 to every class).
        """
        self._check_fitted()
        missing = [c for c in self.feature_names_ if c not in X.columns]
        if missing:
            raise ValueError(f"X is missing columns: {missing}")
        if X[self.feature_names_].isna().any().any():
            raise ValueError("missing values are not supported; impute or drop them first")

        jll = np.tile(self.class_log_prior_.to_numpy(), (len(X), 1))

        for name in self.categorical_:
            table = self.category_log_prob_[name]
            # Row position of each value in the table, -1 for unseen values.
            pos = table.index.get_indexer(X[name])
            contribution = table.to_numpy()[np.clip(pos, 0, None)]
            contribution[pos < 0] = 0.0
            jll += contribution

        if self.numerical_:
            x = X[self.numerical_].to_numpy(dtype=float)[:, None, :]  # rows x 1 x features
            mean = self.theta_.to_numpy()[None, :, :]  # 1 x classes x features
            var = self.var_.to_numpy()[None, :, :]
            jll += gaussian_log_pdf(x, mean, var).sum(axis=2)

        return pd.DataFrame(jll, index=X.index, columns=self.classes_)

    def predict_log_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """log P(c | x) = log P(c, x) - log sum_c' P(c', x)."""
        jll = self.joint_log_likelihood(X)
        return jll.sub(log_sum_exp(jll.to_numpy(), axis=1), axis=0)

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Posterior probabilities P(c | x). Every row sums to 1."""
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """The class with the largest posterior for every row."""
        jll = self.joint_log_likelihood(X)
        return self.classes_[np.argmax(jll.to_numpy(), axis=1)]

    def score(self, X: pd.DataFrame, y: Sequence | pd.Series) -> float:
        """Accuracy: share of rows where the prediction equals the label."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def _check_fitted(self) -> None:
        if not hasattr(self, "classes_"):
            raise RuntimeError("call fit before predicting")
