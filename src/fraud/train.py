"""Train, compare and save a fraud model.

    python -m fraud.train                # synthetic data, writes data/ and artifacts/

Key ideas this script demonstrates:
  * time-based split (train past -> validate -> test future), never random
  * accuracy is useless at ~1% fraud, so we use PR-AUC / precision / recall
  * the decision threshold is chosen from business cost, not fixed at 0.5
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import generate_transactions
from .features import FEATURE_COLUMNS, LINEAR_COLUMNS, build_feature_frame


def pick_threshold(y, score, amount, review_cost: float) -> float:
    """Threshold minimising: (value of fraud we miss) + review_cost * (alerts raised)."""
    order = np.argsort(-score, kind="stable")
    s, fa = score[order], (amount * y)[order]
    n = len(s)
    cost = np.empty(n + 1)
    cost[0] = fa.sum()                                   # flag nothing
    cost[1:] = (fa.sum() - np.cumsum(fa)) + review_cost * np.arange(1, n + 1)
    k = int(np.argmin(cost))
    if k == 0:
        return float("inf")
    return float((s[k - 1] + s[k]) / 2) if k < n else float(s[-1])


def evaluate(y, score, amount, thr: float, review_cost: float) -> dict:
    flagged = score >= thr
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum())
    missed = float(amount[~flagged & (y == 1)].sum())
    cost = missed + review_cost * int(flagged.sum())
    no_model = float(amount[y == 1].sum())
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "threshold": thr, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
        "alerts": tp + fp, "alert_rate": (tp + fp) / len(y),
        "cost_with_model": cost, "cost_no_model": no_model,
        "cost_saved_pct": 100 * (1 - cost / no_model) if no_model else 0.0,
    }


def run(n_users, days, fraud_rate, review_cost, data_dir: Path, out_dir: Path, seed=42, quiet=False):
    log = (lambda *a, **k: None) if quiet else print
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = generate_transactions(n_users, days, fraud_rate, seed)
    df.to_csv(data_dir / "transactions.csv", index=False)
    X = build_feature_frame(df)
    y = df["is_fraud"].to_numpy()
    amt = df["amount"].to_numpy()

    n = len(df)
    i1, i2 = int(.70 * n), int(.85 * n)                  # df is time-sorted
    tr, va, te = slice(0, i1), slice(i1, i2), slice(i2, n)
    split_ts = float(df["timestamp"].iloc[i2])
    log(f"{n:,} txns | fraud rate {y.mean():.2%} | train/val/test = "
        f"{i1:,}/{i2 - i1:,}/{n - i2:,} (time-ordered)")
    log(f"'Always predict not-fraud' accuracy on test: {1 - y[te].mean():.2%}  <- why accuracy is useless\n")

    lin_idx = [FEATURE_COLUMNS.index(c) for c in LINEAR_COLUMNS]
    Xn = X.to_numpy(dtype=float)
    models = {
        "logistic_regression": (
            make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
            lin_idx),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
                                           class_weight="balanced", random_state=seed,
                                           categorical_features=[FEATURE_COLUMNS.index("category_code")]),
            list(range(len(FEATURE_COLUMNS)))),
    }

    results, fitted = {}, {}
    for name, (model, cols) in models.items():
        model.fit(Xn[tr][:, cols], y[tr])
        sv = model.predict_proba(Xn[va][:, cols])[:, 1]
        st = model.predict_proba(Xn[te][:, cols])[:, 1]
        thr = pick_threshold(y[va], sv, amt[va], review_cost)
        results[name] = {"val_pr_auc": float(average_precision_score(y[va], sv)),
                         "test": evaluate(y[te], st, amt[te], thr, review_cost)}
        fitted[name] = (model, cols)

    log(f"{'model':<26}{'PR-AUC':>8}{'ROC-AUC':>9}{'prec':>7}{'recall':>8}{'alerts':>8}{'$ saved':>9}")
    for name, r in results.items():
        t = r["test"]
        log(f"{name:<26}{t['pr_auc']:>8.3f}{t['roc_auc']:>9.3f}{t['precision']:>7.2f}"
            f"{t['recall']:>8.2f}{t['alerts']:>8d}{t['cost_saved_pct']:>8.1f}%")
    log(f"(test fraud base rate = PR-AUC of a random model = {y[te].mean():.4f}; "
        f"review cost per alert = {review_cost})")

    best = max(results, key=lambda k: results[k]["val_pr_auc"])
    model, cols = fitted[best]
    log(f"\nBest on validation: {best}")

    imp = permutation_importance(model, Xn[te][:, cols], y[te], scoring="average_precision",
                                 n_repeats=3, random_state=0)
    ranked = sorted(zip([FEATURE_COLUMNS[i] for i in cols], imp.importances_mean),
                    key=lambda p: -p[1])
    log("Top features (permutation importance on test, drop in PR-AUC):")
    for f, v in ranked[:6]:
        log(f"  {f:<22}{v:.3f}")

    bundle = {"model": model, "columns": [FEATURE_COLUMNS[i] for i in cols],
              "threshold": results[best]["test"]["threshold"], "review_cost": review_cost,
              "model_name": best, "split_ts": split_ts, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    joblib.dump(bundle, out_dir / "model.joblib")
    report = {"best_model": best, "results": results,
              "top_features": [{"feature": f, "importance": float(v)} for f, v in ranked[:8]],
              "data": {"rows": n, "fraud_rate": float(y.mean()), "split_ts": split_ts}}
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    log(f"\nSaved {out_dir / 'model.joblib'} and metrics.json")
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-users", type=int, default=1500)
    p.add_argument("--days", type=int, default=45)
    p.add_argument("--fraud-rate", type=float, default=0.008)
    p.add_argument("--review-cost", type=float, default=5.0, help="cost of manually reviewing one alert")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    a = p.parse_args()
    run(a.n_users, a.days, a.fraud_rate, a.review_cost, a.data_dir, a.out_dir)


if __name__ == "__main__":
    main()
