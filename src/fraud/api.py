"""HTTP service.   uvicorn fraud.api:app --port 8000

POST /score   -> fraud probability, flag, reasons
GET  /health  -> liveness + model info
GET  /stats   -> request count, flag rate, latency percentiles

State lives in process memory, so run ONE worker. Multiple workers/replicas need a shared
state store (Redis) behind `FeatureEngine`.
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .scorer import FraudScorer

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.joblib")
HISTORY_CSV = os.getenv("HISTORY_CSV", "")          # optional: warm up user state at startup

_lock = threading.Lock()
_state: dict = {"scorer": None, "latencies": [], "n": 0, "flagged": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    scorer = FraudScorer(MODEL_PATH)
    if HISTORY_CSV and os.path.exists(HISTORY_CSV):
        df = pd.read_csv(HISTORY_CSV)
        scorer.replay(df[df["timestamp"] < scorer.split_ts].to_dict("records"))
    _state["scorer"] = scorer
    yield


app = FastAPI(title="Fraud Detection API", lifespan=lifespan)


class Transaction(BaseModel):
    user_id: str | int
    amount: float = Field(gt=0)
    merchant_category: str
    country: str
    is_online: bool = False
    timestamp: float | None = Field(default=None, description="unix seconds; defaults to now")


@app.get("/health")
def health():
    s = _state["scorer"]
    return {"status": "ok", "model": s.model_name, "threshold": s.threshold}


@app.post("/score")
def score(txn: Transaction):
    d = txn.model_dump()
    if d["timestamp"] is None:
        d["timestamp"] = time.time()
    d["is_online"] = int(d["is_online"])
    with _lock:                                       # per-user state must update atomically
        try:
            out = _state["scorer"].score(d)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        _state["n"] += 1
        _state["flagged"] += int(out["is_flagged"])
        _state["latencies"].append(out["timing_ms"]["total"])
        del _state["latencies"][:-5000]
    return out


@app.get("/stats")
def stats():
    lat = np.array(_state["latencies"] or [0.0])
    n = max(_state["n"], 1)
    return {"requests": _state["n"], "flag_rate": _state["flagged"] / n,
            "latency_ms": {p: float(np.percentile(lat, q)) for p, q in (("p50", 50), ("p95", 95), ("p99", 99))}}
