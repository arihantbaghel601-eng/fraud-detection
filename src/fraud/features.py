"""Stateful, point-in-time feature engineering.

The SAME code computes features for training (replaying history in time order) and for
serving (one transaction at a time). That removes training/serving skew, the most common
silent bug in production fraud systems.

Rule that prevents leakage: features for a transaction are computed from state built from
strictly EARLIER transactions; only then is the transaction added to the state.

The state store is a tiny interface (get/put). `InMemoryStateStore` is used here; swapping
in Redis means serialising `UserState` and implementing the same two methods.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import pandas as pd

from .data import CATEGORIES, RISKY_CATEGORIES

HOUR, DAY = 3_600, 86_400
_CAT_INDEX = {c: i for i, c in enumerate(CATEGORIES)}

FEATURE_COLUMNS = [
    "log_amount", "hour", "is_night", "is_online", "category_code", "is_risky_category",
    "n_prior_txns", "log_time_since_last", "txn_count_1h", "txn_count_24h",
    "log_amount_sum_1h", "amount_ratio", "amount_zscore", "is_new_country", "n_countries_seen",
]
# Columns that make sense for a linear model (ordinal codes do not).
LINEAR_COLUMNS = [c for c in FEATURE_COLUMNS if c not in ("category_code", "hour")]


@dataclass
class UserState:
    recent: deque = field(default_factory=deque)   # (timestamp, amount) within last 24h
    n: int = 0
    mean_log: float = 0.0                          # running mean of log1p(amount)  (Welford)
    m2_log: float = 0.0
    countries: set = field(default_factory=set)
    last_ts: float | None = None


class InMemoryStateStore:
    def __init__(self):
        self._d: dict[str, UserState] = {}

    def get(self, key: str) -> UserState | None:
        return self._d.get(key)

    def put(self, key: str, state: UserState) -> None:
        self._d[key] = state


class FeatureEngine:
    def __init__(self, store: InMemoryStateStore | None = None):
        self.store = store or InMemoryStateStore()

    @staticmethod
    def _key(txn) -> str:
        return str(txn["user_id"])

    def compute(self, txn) -> dict:
        """Features for `txn` from past state. Does NOT modify state."""
        cat = txn["merchant_category"]
        if cat not in _CAT_INDEX:
            raise ValueError(f"unknown merchant_category: {cat!r}")
        ts, amount = float(txn["timestamp"]), float(txn["amount"])
        log_amt = math.log1p(amount)
        s = self.store.get(self._key(txn))

        c1 = c24 = 0
        sum1 = 0.0
        n = 0
        tsl = math.log1p(30 * DAY)                 # "never seen before"
        ratio, z, new_country, n_ctry = 1.0, 0.0, 0, 0
        if s is not None and s.n > 0:
            n = s.n
            for t, a in reversed(s.recent):
                age = ts - t
                if age > DAY:
                    break
                if age < 0:
                    continue
                c24 += 1
                if age <= HOUR:
                    c1 += 1
                    sum1 += a
            tsl = math.log1p(max(ts - s.last_ts, 0.0))
            new_country = int(txn["country"] not in s.countries)
            n_ctry = len(s.countries)
            if n >= 3:
                std = math.sqrt(s.m2_log / (n - 1))
                z = max(-5.0, min(10.0, (log_amt - s.mean_log) / max(std, 0.25)))
                ratio = min(100.0, (1 + amount) / math.exp(s.mean_log))

        hour = int((ts % DAY) // HOUR)
        return {
            "log_amount": log_amt, "hour": float(hour), "is_night": float(hour < 6),
            "is_online": float(txn["is_online"]), "category_code": float(_CAT_INDEX[cat]),
            "is_risky_category": float(cat in RISKY_CATEGORIES),
            "n_prior_txns": float(n), "log_time_since_last": tsl,
            "txn_count_1h": float(c1), "txn_count_24h": float(c24),
            "log_amount_sum_1h": math.log1p(sum1), "amount_ratio": ratio, "amount_zscore": z,
            "is_new_country": float(new_country), "n_countries_seen": float(n_ctry),
        }

    def update(self, txn) -> None:
        """Add `txn` to the user's state (call AFTER computing its features)."""
        key = self._key(txn)
        s = self.store.get(key) or UserState()
        ts, amount = float(txn["timestamp"]), float(txn["amount"])
        s.recent.append((ts, amount))
        while s.recent and ts - s.recent[0][0] > DAY:
            s.recent.popleft()
        x = math.log1p(amount)
        s.n += 1
        d = x - s.mean_log
        s.mean_log += d / s.n
        s.m2_log += d * (x - s.mean_log)
        s.countries.add(txn["country"])
        s.last_ts = ts if s.last_ts is None else max(s.last_ts, ts)
        self.store.put(key, s)

    def compute_and_update(self, txn) -> dict:
        f = self.compute(txn)
        self.update(txn)
        return f


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Replay a time-sorted transaction table and return one feature row per transaction."""
    engine = FeatureEngine()
    feats = [engine.compute_and_update(t) for t in df.to_dict("records")]
    return pd.DataFrame(feats, index=df.index, columns=FEATURE_COLUMNS)
