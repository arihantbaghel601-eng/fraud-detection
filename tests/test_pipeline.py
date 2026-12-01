import tempfile
import unittest
from pathlib import Path

import numpy as np

from fraud.data import generate_transactions
from fraud.scorer import FraudScorer
from fraud.train import pick_threshold, run


class ThresholdTests(unittest.TestCase):
    def test_hand_computed_threshold(self):
        # scores high->low: 0.9(fraud $100), 0.8(legit), 0.3(fraud $10), 0.1(legit)
        y = np.array([1, 0, 1, 0]); s = np.array([0.9, 0.8, 0.3, 0.1])
        a = np.array([100., 20., 10., 20.])
        # review cost 5: flag top1 -> miss 10 + 5 = 15 ; top3 -> 0 + 15 = 15 ; none -> 110
        # k=1 is the first minimum -> threshold between 0.9 and 0.8
        thr = pick_threshold(y, s, a, review_cost=5.0)
        self.assertTrue(0.8 < thr <= 0.9)

    def test_never_flag_when_review_costs_more_than_fraud(self):
        y = np.array([1, 0]); s = np.array([0.9, 0.1]); a = np.array([2., 2.])
        self.assertEqual(pick_threshold(y, s, a, review_cost=50.0), float("inf"))


class DataTests(unittest.TestCase):
    def test_generator_shape_and_order(self):
        df = generate_transactions(200, 20, 0.01, seed=1)
        self.assertTrue(df["timestamp"].is_monotonic_increasing)
        self.assertTrue(0.005 < df["is_fraud"].mean() < 0.02)
        self.assertEqual(df["txn_id"].tolist(), list(range(len(df))))

    def test_deterministic(self):
        a = generate_transactions(100, 10, seed=7)
        b = generate_transactions(100, 10, seed=7)
        self.assertTrue(a.equals(b))


class EndToEndTests(unittest.TestCase):
    def test_train_and_score(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rep = run(400, 30, 0.01, 5.0, d / "data", d / "art", quiet=True)
            best = rep["results"][rep["best_model"]]["test"]
            self.assertGreater(best["pr_auc"], 0.3)       # far above ~1% base rate
            sc = FraudScorer(d / "art" / "model.joblib")
            out = sc.score({"user_id": 1, "timestamp": 1e6, "amount": 20.0,
                            "merchant_category": "grocery", "country": "IN", "is_online": 0})
            self.assertTrue(0.0 <= out["fraud_probability"] <= 1.0)
            self.assertIn("total", out["timing_ms"])


if __name__ == "__main__":
    unittest.main()
