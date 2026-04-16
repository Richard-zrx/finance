from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

import ff3_sketch2_pipeline as sp


class TestFF3Sketch2Pipeline(unittest.TestCase):
    def test_allocate_proportional_budget_matches_total(self) -> None:
        lengths = np.array([5, 8, 12, 15])
        alloc = sp._allocate_proportional_budget(lengths, total=10)
        self.assertEqual(int(alloc.sum()), 10)
        self.assertTrue(np.all(alloc >= 1))
        self.assertTrue(np.all(alloc <= lengths))

    def test_time_stratified_leverage_sketch_covers_each_stratum(self) -> None:
        x1 = np.linspace(-1.0, 1.0, 20)
        x2 = x1 * x1
        x3 = np.sin(np.linspace(0.0, 2.0, 20))
        X = np.column_stack([np.ones(20), x1, x2, x3])
        idx, weights = sp._time_stratified_leverage_sketch(
            X,
            rho=0.4,
            seed=42,
            ticker="AAPL",
            n_strata=4,
            uniform_mix=0.05,
        )

        strata = sp._make_time_strata(20, 4)
        self.assertEqual(len(idx), 8)
        self.assertEqual(len(weights), 8)
        self.assertTrue(np.all(weights > 0))
        for chunk in strata:
            self.assertTrue(any(int(i) in set(chunk.tolist()) for i in idx))

    def test_fit_weighted_huber_params_handles_outlier(self) -> None:
        x = np.linspace(-2.0, 2.0, 21)
        X = np.column_stack([np.ones(len(x)), x])
        y = 1.5 + (2.0 * x)
        y[-1] += 20.0
        params = sp._fit_weighted_huber_params(X, y, sample_weight=np.ones(len(y)))
        self.assertAlmostEqual(float(params[0]), 1.5, places=1)
        self.assertAlmostEqual(float(params[1]), 2.0, places=1)

    def test_fit_one_ticker_sketch2_returns_row(self) -> None:
        idx = pd.date_range("2020-01-01", periods=60, freq="D")
        mkt = np.linspace(-1.0, 1.0, 60)
        smb = np.sin(np.linspace(0.0, 3.0, 60))
        hml = np.cos(np.linspace(0.0, 2.0, 60))
        rf = np.full(60, 0.02)
        y = 0.1 + (1.2 * mkt) + (0.3 * smb) - (0.2 * hml)
        ret_pct = y + rf
        px = 100.0 * np.cumprod(1.0 + (ret_pct / 100.0))
        aligned = pd.DataFrame(
            {
                "px": px,
                "ret_pct": ret_pct,
                "Mkt-RF": mkt,
                "SMB": smb,
                "HML": hml,
                "RF": rf,
            },
            index=idx,
        )

        row = sp._fit_one_ticker(
            ticker="TEST",
            aligned=aligned,
            method="sketch2_rlm",
            rho=0.3,
            seed=42,
            n_strata=6,
            uniform_mix=0.05,
        )
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row.method, "sketch2_rlm")
        self.assertEqual(row.nobs_train, 48)
        self.assertEqual(row.nobs_test, 12)


if __name__ == "__main__":
    unittest.main()
