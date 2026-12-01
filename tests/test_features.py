import unittest

from fraud.features import FeatureEngine


def txn(user=1, ts=1_000_000.0, amount=50.0, cat="grocery", country="IN", online=0):
    return {"user_id": user, "timestamp": ts, "amount": amount,
            "merchant_category": cat, "country": country, "is_online": online}


class FeatureTests(unittest.TestCase):
    def test_first_transaction_has_no_history(self):
        f = FeatureEngine().compute(txn())
        self.assertEqual(f["n_prior_txns"], 0)
        self.assertEqual(f["txn_count_1h"], 0)
        self.assertEqual(f["is_new_country"], 0)

    def test_compute_does_not_mutate_state(self):
        e = FeatureEngine()
        e.compute(txn())
        self.assertIsNone(e.store.get("1"))

    def test_features_exclude_the_current_transaction(self):
        e = FeatureEngine()
        e.update(txn(ts=1000))
        f = e.compute(txn(ts=1060))
        self.assertEqual(f["txn_count_1h"], 1)       # only the earlier one
        self.assertEqual(f["n_prior_txns"], 1)

    def test_velocity_windows(self):
        e = FeatureEngine()
        base = 10 * 86_400
        for dt in (-80_000, -7_200, -1_800, -60):    # 24h+ ago? no: 22.2h, 2h, 30m, 1m ago
            e.update(txn(ts=base + dt))
        f = e.compute(txn(ts=base))
        self.assertEqual(f["txn_count_1h"], 2)
        self.assertEqual(f["txn_count_24h"], 4)

    def test_old_transactions_leave_24h_window(self):
        e = FeatureEngine()
        e.update(txn(ts=0))
        f = e.compute(txn(ts=3 * 86_400))
        self.assertEqual(f["txn_count_24h"], 0)

    def test_new_country_flag(self):
        e = FeatureEngine()
        e.update(txn(country="IN"))
        self.assertEqual(e.compute(txn(ts=2_000_000, country="IN"))["is_new_country"], 0)
        self.assertEqual(e.compute(txn(ts=2_000_000, country="US"))["is_new_country"], 1)

    def test_amount_anomaly(self):
        e = FeatureEngine()
        for i in range(10):
            e.update(txn(ts=1000 * i, amount=40 + i))
        f = e.compute(txn(ts=20_000, amount=900))
        self.assertGreater(f["amount_zscore"], 3)
        self.assertGreater(f["amount_ratio"], 10)

    def test_users_are_isolated(self):
        e = FeatureEngine()
        e.update(txn(user=1))
        self.assertEqual(e.compute(txn(user=2))["n_prior_txns"], 0)

    def test_unknown_category_rejected(self):
        with self.assertRaises(ValueError):
            FeatureEngine().compute(txn(cat="nonsense"))


if __name__ == "__main__":
    unittest.main()
