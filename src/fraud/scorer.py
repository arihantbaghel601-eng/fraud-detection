"""Real-time scorer: features -> model -> probability + reason codes."""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np

from .features import FeatureEngine


def reason_codes(f: dict) -> list[str]:
    """Cheap, human-readable explanations (rules over features, not a model explanation)."""
    r = []
    if f["is_new_country"]:
        r.append("new_country_for_user")
    if f["amount_zscore"] > 3 or f["amount_ratio"] > 4:
        r.append("amount_far_above_user_normal")
    if f["txn_count_1h"] >= 4:
        r.append("high_velocity_last_hour")
    if f["is_risky_category"] and f["is_online"]:
        r.append("risky_online_category")
    if f["is_night"]:
        r.append("unusual_hour")
    return r


class FraudScorer:
    def __init__(self, model_path: str | Path, engine: FeatureEngine | None = None):
        b = joblib.load(model_path)
        self.model, self.columns = b["model"], b["columns"]
        self.threshold, self.split_ts = b["threshold"], b["split_ts"]
        self.model_name = b["model_name"]
        self.engine = engine or FeatureEngine()

    def replay(self, txns) -> int:
        """Warm up per-user state from history without scoring."""
        n = 0
        for t in txns:
            self.engine.update(t)
            n += 1
        return n

    def score(self, txn: dict, update_state: bool = True) -> dict:
        t0 = time.perf_counter()
        f = self.engine.compute(txn)
        t1 = time.perf_counter()
        x = np.array([[f[c] for c in self.columns]])
        p = float(self.model.predict_proba(x)[0, 1])
        t2 = time.perf_counter()
        if update_state:
            self.engine.update(txn)
        return {
            "fraud_probability": p, "is_flagged": p >= self.threshold,
            "threshold": self.threshold, "reasons": reason_codes(f),
            "timing_ms": {"features": (t1 - t0) * 1e3, "model": (t2 - t1) * 1e3,
                          "total": (time.perf_counter() - t0) * 1e3},
        }
