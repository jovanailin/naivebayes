# Naive Bayes from scratch

A Naive Bayes classifier for tables that mix categorical and numerical columns, written with NumPy and pandas only.
Categorical columns are counted with Laplace smoothing, numerical columns get a normal distribution per class, and
everything is computed in logs. scikit-learn is used only as a reference in the tests and in the notebook.

The example data is a table of 200 patients. The task is to predict which of five drugs a patient was given from
age, sex, blood pressure, cholesterol, and the sodium (`Na`) and potassium (`K`) levels in the blood.

Read the full explanation in the blog post
[Naive Bayes from scratch in Python with NumPy](https://jovanailin.github.io/posts/learn/04-naive-bayes/).
For a step-by-step run with outputs, open [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb).

## Results

Stratified 5-fold cross-validation, repeated with 10 different shuffles. The majority baseline, always answering
`drugY`, is 45.5%.

| Model | Training accuracy | Cross-validated accuracy |
|---|---|---|
| Categories only: Sex, BP, Cholesterol | 52.5% | 46.7% (std 1.2) |
| Mixed: categories counted, numbers as normal distributions | 91.0% | 87.0% (std 1.3) |
| Mixed, with `Na / K` as one feature instead of `Na` and `K` | 99.0% | 96.3% (std 0.8) |

The jump to 96.3% comes from the feature, not the model: `drugY` is every patient whose `Na / K` ratio is above 15,
and Naive Bayes cannot see a ratio unless it is given one. Against scikit-learn (`CategoricalNB` plus `GaussianNB`,
combined by hand) the largest difference in any posterior probability is 2.2e-15.

## Usage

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

## Run it

```bash
git clone https://github.com/jovanailin/naivebayes.git
cd naivebayes
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

pytest                   # 19 tests
jupyter notebook notebooks/walkthrough.ipynb
```

## Layout

```
data/drug.csv                  200 patients with the drug they were given
data/drug_new.csv              4 patients without a label
notebooks/walkthrough.ipynb    step by step run, with charts and the scikit-learn comparison
src/naive_bayes/model.py       NaiveBayes, gaussian_log_pdf, log_sum_exp
src/naive_bayes/evaluation.py  accuracy, confusion_matrix, stratified_kfold, cross_val_predict
tests/                         hand-checkable cases and the comparison with scikit-learn
pyproject.toml
```

## About the data

The table is small and very regular: the drug follows a few clean rules on the ratio, blood pressure, cholesterol
and age, which suggests it is a teaching dataset and not real clinical records. The accuracies above say how well
Naive Bayes recovers those rules. They say nothing about prescribing drugs.
