"""Synthetic card-transaction generator with injected fraud patterns.

Why synthetic? Public datasets (like the Kaggle one) have anonymised features, so you
cannot build realistic per-user features such as "velocity" or "new country". Here we
control the world, so we can build and test the whole pipeline end to end.

Three fraud patterns are injected (some deliberately hard to spot):
  * account takeover : large, risky-category, often foreign, often at night
  * card testing     : a burst of tiny online charges, sometimes followed by one big one
  * stolen card      : a few in-person purchases in a foreign country
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAY = 86_400
CATEGORIES = [
    "grocery", "restaurant", "fuel", "travel", "electronics", "clothing",
    "entertainment", "utilities", "jewelry", "gift_cards", "atm_cash", "online_services",
]
RISKY_CATEGORIES = {"electronics", "jewelry", "gift_cards", "atm_cash", "online_services"}
COUNTRIES = ["IN", "US", "GB", "AE", "SG", "DE"]

_CAT_BASE = np.array([.22, .16, .09, .04, .05, .08, .06, .08, .02, .02, .05, .13])
_RISKY_IDX = [i for i, c in enumerate(CATEGORIES) if c in RISKY_CATEGORIES]


def generate_transactions(n_users: int = 1500, days: int = 45,
                          fraud_rate: float = 0.008, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_c = len(COUNTRIES)

    users = pd.DataFrame({
        "user_id": np.arange(n_users),
        "rate": rng.gamma(2.0, 0.8, n_users) + 0.3,          # txns per day
        "mu": rng.normal(3.5, 0.6, n_users),                  # log-amount centre
        "sigma": rng.uniform(0.4, 0.8, n_users),
        "peak_hour": rng.normal(14, 3, n_users),
        "home": rng.choice(n_c, n_users, p=[.7, .1, .07, .06, .04, .03]),
        "p_online": rng.uniform(0.1, 0.6, n_users),
    })

    # ---- legitimate traffic -------------------------------------------------
    parts = []
    for u in users.itertuples():
        n = rng.poisson(u.rate * days)
        if n == 0:
            continue
        day = rng.integers(0, days, n)
        hour = rng.normal(u.peak_hour, 3.5, n) % 24
        travelling = rng.random(n) < 0.04                     # honest foreign spend
        parts.append(pd.DataFrame({
            "user_id": u.user_id,
            "timestamp": day * DAY + hour * 3600,
            "amount": np.clip(np.round(rng.lognormal(u.mu, u.sigma, n), 2), 0.5, None),
            "cat": rng.choice(len(CATEGORIES), n, p=rng.dirichlet(_CAT_BASE * 30)),
            "country": np.where(travelling, rng.integers(0, n_c, n), u.home),
            "is_online": (rng.random(n) < u.p_online).astype(int),
            "is_fraud": 0,
            "fraud_type": "",
        }))
    normal = pd.concat(parts, ignore_index=True)

    # ---- fraud --------------------------------------------------------------
    def foreign(home: int) -> int:
        return int(rng.choice([c for c in range(n_c) if c != home]))

    rows, target = [], int(fraud_rate * len(normal))
    while len(rows) < target:
        u = users.iloc[int(rng.integers(n_users))]
        typical = float(np.exp(u.mu + u.sigma ** 2 / 2))
        start = rng.uniform(DAY, days * DAY)                  # leave day 0 clean (history)
        kind = rng.choice(["account_takeover", "card_testing", "stolen_card"], p=[.5, .3, .2])
        home = int(u.home)

        if kind == "account_takeover":
            k = int(rng.integers(1, 7))
            offs = np.sort(rng.uniform(0, 5400, k))
            mimic = rng.random() < 0.25                       # hard case: looks normal
            mult = rng.lognormal(0.3, 0.3) if mimic else rng.lognormal(1.5, 0.5)
            for o in offs:
                abroad = (not mimic) and rng.random() < 0.7
                rows.append((u.user_id, start + o, typical * mult * rng.uniform(.7, 1.3),
                             int(rng.integers(len(CATEGORIES))) if mimic else int(rng.choice(_RISKY_IDX)),
                             foreign(home) if abroad else home,
                             int(rng.random() < (u.p_online if mimic else .8)), kind))
        elif kind == "card_testing":
            k = int(rng.integers(4, 13))
            offs = np.sort(rng.uniform(0, 300, k))
            abroad = rng.random() < .5
            for i, o in enumerate(offs):
                big = (i == k - 1) and rng.random() < .5
                rows.append((u.user_id, start + o,
                             typical * rng.uniform(2, 5) if big else rng.uniform(.5, 5),
                             int(rng.choice([CATEGORIES.index("online_services"),
                                             CATEGORIES.index("gift_cards")])),
                             foreign(home) if abroad else home, 1, kind))
        else:  # stolen_card
            k = int(rng.integers(1, 4))
            offs = np.sort(rng.uniform(0, 7200, k))
            abroad = rng.random() < .8
            for o in offs:
                rows.append((u.user_id, start + o, typical * rng.uniform(1.5, 4),
                             int(rng.choice(_RISKY_IDX)),
                             foreign(home) if abroad else home, 0, kind))

    fraud = pd.DataFrame(rows, columns=["user_id", "timestamp", "amount", "cat",
                                        "country", "is_online", "fraud_type"])
    fraud["amount"] = fraud["amount"].round(2).clip(lower=0.5)
    fraud["is_fraud"] = 1

    df = pd.concat([normal, fraud], ignore_index=True).sort_values("timestamp", kind="stable")
    df["merchant_category"] = df["cat"].map(dict(enumerate(CATEGORIES)))
    df["country"] = df["country"].map(dict(enumerate(COUNTRIES)))
    df = df.drop(columns="cat").reset_index(drop=True)
    df.insert(0, "txn_id", df.index)
    # NOTE: `fraud_type` is for analysis only. It must never be used as a model feature.
    return df[["txn_id", "user_id", "timestamp", "amount", "merchant_category",
               "country", "is_online", "is_fraud", "fraud_type"]]
