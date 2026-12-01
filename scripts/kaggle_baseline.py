"""Stage-1 learning script for the real Kaggle 'Credit Card Fraud Detection' dataset.

    1. Download creditcard.csv from kaggle.com/datasets/mlg-ulb/creditcardfraud
    2. python scripts/kaggle_baseline.py path/to/creditcard.csv

Columns: Time, V1..V28 (anonymised), Amount, Class (1 = fraud).
The data is ordered by Time, so we split by time (first 80% train, last 20% test).
"""
import sys

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(sys.argv[1]).sort_values("Time")
X, y = df.drop(columns=["Class"]), df["Class"].to_numpy()
cut = int(0.8 * len(df))
Xtr, Xte, ytr, yte = X.iloc[:cut], X.iloc[cut:], y[:cut], y[cut:]

print(f"fraud rate {y.mean():.3%} | 'always not-fraud' accuracy on test = {1 - yte.mean():.3%}")
models = {
    "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
    "hist_gradient_boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=0),
}
for name, m in models.items():
    m.fit(Xtr, ytr)
    s = m.predict_proba(Xte)[:, 1]
    p, r, _, _ = precision_recall_fscore_support(yte, s >= 0.5, average="binary", zero_division=0)
    print(f"{name:<26} PR-AUC {average_precision_score(yte, s):.3f} | @0.5 precision {p:.2f} recall {r:.2f}")
