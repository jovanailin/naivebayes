# Naive Bayes from scratch

A Naive Bayes classifier for tables that mix categorical and numerical columns, written with NumPy and pandas only.
I wrote it to understand what the algorithm does step by step, and what a library does for me in the background.
scikit-learn is used only as a reference in the tests and in the notebook, never inside the model.

The example data is a table of 200 patients. The task is to predict which of five drugs a patient was given from
age, sex, blood pressure, cholesterol, and the sodium (`Na`) and potassium (`K`) levels in the blood.

## The algorithm

For a row with features `x = (x_1, ..., x_d)` Bayes' theorem gives the probability of each class `c`:

```
P(c | x) = P(c) * P(x | c) / P(x)
```

The naive assumption is that the features are independent once the class is known, so `P(x | c)` splits into one
factor per feature:

```
P(c | x)  is proportional to  P(c) * P(x_1 | c) * ... * P(x_d | c)
```

Every factor is estimated directly from the training rows:

```
prior                 P(c)         = N_c / N
categorical feature   P(x_j=v | c) = (count(v, c) + alpha) / (N_c + alpha * K_j)
numerical feature     P(x_j | c)   = Normal(x_j; mean_jc, var_jc)
```

`N_c` is the number of rows of class `c`, `K_j` the number of distinct values of feature `j`, and `alpha` the
Laplace smoothing constant, which keeps a zero count from becoming a zero probability.

The model never multiplies the probabilities. It adds their logarithms and normalises at the end:

```
log P(c, x) = log P(c) + sum_j log P(x_j | c)
log P(c | x) = log P(c, x) - log sum_c' exp(log P(c', x))
```

## How the code is organised

- `src/naive_bayes/model.py`
  - `NaiveBayes(alpha=1.0, var_smoothing=1e-9, priors=None, categorical=None)` with `fit`, `joint_log_likelihood`,
    `predict_log_proba`, `predict_proba`, `predict` and `score`. A column is treated as numerical if its dtype is
    numeric and as categorical otherwise. The `categorical` argument overrides that for integer codes.
  - `gaussian_log_pdf` and `log_sum_exp`, the two small numerical helpers.
- `src/naive_bayes/evaluation.py`: `accuracy`, `confusion_matrix`, `stratified_kfold` and `cross_val_predict`,
  also from scratch, so that the model is evaluated on rows it has not seen.

After `fit` the model holds only tables that can be read: `class_log_prior_`, `category_count_` and
`category_log_prob_` (one table per categorical feature), and `theta_` and `var_` (mean and variance per class for
the numerical features).

Three decisions that are easy to miss:

- A categorical value that was never seen in training is skipped for that row. It adds nothing to any class, which
  is the same as predicting with a model that does not have that feature.
- The variance is the maximum likelihood one (divided by `N_c`), and `var_smoothing` times the largest feature
  variance is added to every variance, the same rule scikit-learn's `GaussianNB` uses.
- Missing values raise an error instead of being handled silently.

## Results

Stratified 5-fold cross-validation, repeated with 10 different shuffles (seeds 0 to 9). The majority baseline,
always answering `drugY`, is 45.5%.

| Model | Training accuracy | Cross-validated accuracy |
|---|---|---|
| All columns as categories (my first version) | 100.0% | 41.6% (std 2.2) |
| Categories only: Sex, BP, Cholesterol | 52.5% | 46.7% (std 1.2) |
| Mixed: categories counted, numbers as normal distributions | 91.0% | 87.0% (std 1.3) |
| Mixed, with `Na / K` as one feature instead of `Na` and `K` | 99.0% | 96.3% (std 0.8) |

Against scikit-learn (`CategoricalNB` for the categories plus `GaussianNB` for the numbers, combined by hand,
because scikit-learn has no single estimator for mixed columns):

- the largest difference in any posterior probability on the 200 rows is 2.2e-15,
- the out-of-fold predictions are identical in all 10 shuffles, so the cross-validated accuracy is the same 87.0%.

Other things I measured:

- Smoothing: cross-validated accuracy is 88.1% for `alpha` of 0, 0.01 and 0.1, 87.0% for 1, 76.9% for 10 and
  66.3% for 100. In this table the zero counts are real structure, so heavy smoothing hurts.
- Priors: with uniform priors instead of class frequencies the accuracy is 85.0%.
- Multiplying probabilities directly: with factors like the ones in this data, the product becomes exactly 0.0
  after 1016 factors. The sum of logs keeps working.

The jump from 87.0% to 96.3% does not come from a better model. In this data `drugY` is every patient whose `Na / K`
ratio is above 15. Naive Bayes looks at `Na` and `K` separately and cannot see a ratio, so it has to be given as a
feature.

## What changed from the first version

The first version was a single notebook with three functions (`apriori`, `model`, `predict`).

| First version | Why it was a problem | Now |
|---|---|---|
| `Age`, `Na` and `K` went through the same counting table as the categories. | `Na` and `K` have 200 distinct values in 200 rows, so the table memorised each patient. Accuracy was 100% on the training rows and 41.6% in cross-validation, below the 45.5% majority baseline. | Numerical columns are modelled with a normal distribution per class. |
| The model was evaluated only on the rows it was trained on, and the README reported 100% accuracy. | That number measured memorisation. | Stratified k-fold cross-validation, written from scratch. Training and cross-validated accuracy are reported side by side. |
| The log probabilities were summed and then turned back with `exp` at the end of `predict`. | With many features `exp` returns 0.0 for every class, so the logs gave no protection. | Everything stays in logs. Posteriors come from `log_sum_exp`. |
| The outputs were unnormalised joint probabilities (numbers around 1e-8). | They looked like class probabilities but did not sum to 1. | `predict_proba` returns posteriors that sum to 1. |
| The fallback for an unseen value was `1 / (column sum + number of values)`, computed on the already normalised table, where every column sum is 1. | It was meant as a smoothed count but was the same constant for every class, so it only worked by accident. | Unseen values are skipped on purpose, and this is documented and tested. |
| The result table was created as integers and then filled with floats and strings. | On current pandas (3.x) the prediction cell stops with a `TypeError`, so the notebook no longer ran top to bottom. | No pre-allocated table. Predictions are computed for all rows at once. |
| `alpha` was fixed inside `model`, priors could not be set, and `predict` handled one row at a time through global variables. | Nothing could be varied or tested. | A class with parameters, vectorised over rows. |
| The README mentioned encoding and normalising, and the notebook imported `OneHotEncoder` and `LabelEncoder`, but none of it was used. | The description did not match the code. | The README describes what the code does. |
| No tests. | Nothing checked the maths. | 19 tests: small cases worked out by hand, and comparisons with scikit-learn. |

The Laplace smoothing itself was correct in the first version: adding `alpha` to every cell and dividing by the
column sum is exactly `(count + alpha) / (N_c + alpha * K)`. So was starting from the log of the prior.

One prediction changed. For the fourth patient in `drug_new.csv` the first version answered `drugY`, the current
model answers `drugC` with probability 0.76. That patient has a ratio of 13.3, low blood pressure and high
cholesterol, and all 16 such patients in the training table got `drugC`.

## How to run

```bash
git clone https://github.com/jovanailin/naivebayes.git
cd naivebayes
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

pytest
jupyter notebook notebooks/walkthrough.ipynb
```

Using the model:

```python
import pandas as pd
from naive_bayes import NaiveBayes

data = pd.read_csv("data/drug.csv")
X, y = data.drop(columns="Drug"), data["Drug"]

model = NaiveBayes(alpha=1.0).fit(X, y)
new = pd.read_csv("data/drug_new.csv")
model.predict(new)        # ['drugY', 'drugY', 'drugX', 'drugC']
model.predict_proba(new)  # one row per patient, one column per drug
```

## Layout

```
data/
  drug.csv                 200 patients with the drug they were given
  drug_new.csv             4 patients without a label
notebooks/
  walkthrough.ipynb        the algorithm step by step, with charts and the scikit-learn comparison
src/naive_bayes/
  model.py                 NaiveBayes, gaussian_log_pdf, log_sum_exp
  evaluation.py            accuracy, confusion_matrix, stratified_kfold, cross_val_predict
tests/
  test_model.py            hand-checkable cases
  test_vs_sklearn.py       comparison with CategoricalNB and GaussianNB
pyproject.toml
```

## About the data

The table is small and very regular: the drug follows a few clean rules on the ratio, blood pressure, cholesterol
and age, which suggests it is a teaching dataset and not real clinical records. The accuracies above say how well
Naive Bayes recovers those rules. They say nothing about prescribing drugs.
