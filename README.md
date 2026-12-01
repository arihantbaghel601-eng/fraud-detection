# Real-time Card Fraud Detection

An end-to-end fraud detection system built from scratch: synthetic data → stateful features →
model → threshold from business cost → real-time scoring API → latency measurement.

```
 transactions ──► FeatureEngine ──► model ──► probability ──► threshold ──► flag + reasons
                   │  ▲  (per-user state: 24h window, running mean/std, countries seen)
                   ▼  │
              StateStore  (in-memory here; Redis in production)

 Training : replay history in time order → same FeatureEngine → fit → pick threshold
 Serving  : one txn → FeatureEngine.compute → model → FeatureEngine.update
```

## Run it

```bash
pip install -r requirements.txt
make train     # generates data, trains 2 models, saves artifacts/model.joblib + metrics.json
make test      # 14 unit/integration tests (no extra deps: plain unittest)
make stream    # replays the held-out future as a live stream, reports latency
make serve     # FastAPI on :8000   (docs at /docs)
make docker    # or run everything in a container
```

Try the API:
```bash
curl -X POST localhost:8000/score -H 'content-type: application/json' -d \
 '{"user_id": 42, "amount": 950, "merchant_category": "gift_cards", "country": "US", "is_online": true}'
```

## Results (synthetic data, 130k txns, 0.8% fraud, time-ordered 70/15/15 split)

| Model | PR-AUC | Precision | Recall | Alerts | Fraud $ saved |
|---|---|---|---|---|---|
| Logistic regression | 0.667 | 0.50 | 0.79 | 157 | 80.7% |
| Gradient boosting (chosen on validation PR-AUC) | **0.861** | **0.86** | 0.81 | **94** | 79.3% |

- A random model scores PR-AUC ≈ 0.005 (the fraud base rate). "Always not-fraud" has 99.5% accuracy, which is why accuracy is not reported.
- Logistic regression saves slightly more dollars but needs 67% more alerts; with a higher review cost the boosted model wins. That is what a cost-based threshold is for.
- Top signals: merchant category, amount vs the user's own history, 1-hour spend, online flag.

**Real-time (single process, CPU, 10k transactions):** p50 0.87 ms, p95 1.18 ms, p99 1.49 ms, about 1,100 txn/s. Feature computation takes 0.012 ms; almost all time is sklearn's `predict_proba` call overhead, so the next optimisation is the model call, not the features.

## Design decisions worth knowing

1. **Time-based split.** Random splits leak the future (a user's later transactions teach the model about earlier ones).
2. **One feature code path.** `FeatureEngine` is used for training and serving, so there is no training/serving skew.
3. **Point-in-time features.** Features come from strictly earlier transactions; the current one is added to state only afterwards (tested).
4. **Cost-based threshold.** Minimises `missed fraud $ + review_cost × alerts` on the validation set, not a fixed 0.5.
5. **`fraud_type` is never a feature.** It exists in the data for analysis only.

## Layout

```
src/fraud/data.py        synthetic generator (3 fraud patterns, some deliberately hard)
src/fraud/features.py    stateful features + state store interface
src/fraud/train.py       split, models, metrics, threshold, importance, save
src/fraud/scorer.py      load model, score one txn, reason codes
src/fraud/api.py         FastAPI: /score /health /stats
src/fraud/stream_sim.py  stream replay + latency percentiles
scripts/kaggle_baseline.py   same ideas on the real Kaggle dataset (anonymised features)
tests/                   features, threshold maths, generator, end-to-end
```

Read in this order: `data.py` → `features.py` → `train.py` → `scorer.py` → `api.py`.

## Limitations (be honest about these)

- **Synthetic data.** The fraud patterns are ones I wrote, so the scores show the pipeline works, not how it would do on real fraud. Run `scripts/kaggle_baseline.py` for a real-data reference.
- **Labels are instant.** Real chargeback labels arrive days or weeks late; training needs label-delay handling.
- **In-memory state, one worker.** Scaling out needs Redis (or similar) behind the `get/put` interface in `features.py`.
- **No drift monitoring, auth, or retraining job yet.**

## Next steps

1. Run the Kaggle baseline and compare with the synthetic results.
2. Swap `HistGradientBoostingClassifier` for LightGBM and benchmark latency.
3. Implement a Redis `StateStore`; replace the replay loop with a Kafka consumer.
4. Add feature/score drift monitoring (PSI) and a scheduled retrain.
5. Add SHAP explanations instead of rule-based reason codes.
