"""Replay the held-out future as a live stream and measure per-transaction latency.

    python -m fraud.stream_sim --n 20000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .scorer import FraudScorer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts/model.joblib")
    p.add_argument("--data", default="data/transactions.csv")
    p.add_argument("--n", type=int, default=20000, help="max stream transactions to score")
    a = p.parse_args()

    scorer = FraudScorer(a.model)
    df = pd.read_csv(a.data).sort_values("timestamp")
    history = df[df["timestamp"] < scorer.split_ts]
    stream = df[df["timestamp"] >= scorer.split_ts].head(a.n)

    scorer.replay(history.to_dict("records"))
    print(f"warmed state with {len(history):,} historical txns; streaming {len(stream):,} new ones")

    tot, feat, mod, flagged, caught = [], [], [], 0, 0
    t_start = time.perf_counter()
    for t in stream.to_dict("records"):
        out = scorer.score(t)
        tm = out["timing_ms"]
        tot.append(tm["total"]); feat.append(tm["features"]); mod.append(tm["model"])
        if out["is_flagged"]:
            flagged += 1
            caught += int(t["is_fraud"])
    wall = time.perf_counter() - t_start

    pct = lambda a_, q: float(np.percentile(a_, q))
    res = {
        "transactions": len(stream), "throughput_tps": len(stream) / wall,
        "latency_ms": {"p50": pct(tot, 50), "p95": pct(tot, 95), "p99": pct(tot, 99), "mean": float(np.mean(tot))},
        "avg_ms_features": float(np.mean(feat)), "avg_ms_model": float(np.mean(mod)),
        "flagged": flagged, "frauds_caught": caught, "frauds_in_stream": int(stream["is_fraud"].sum()),
    }
    print(json.dumps(res, indent=2))
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/latency.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
