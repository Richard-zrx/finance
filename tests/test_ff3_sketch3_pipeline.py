from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

import ff3_sketch3_pipeline as sp


class TestFF3Sketch3Pipeline(unittest.TestCase):
    def test_compute_recency_weights_is_increasing(self) -> None:
        weights = sp._compute_recency_weights(8, decay_lambda=3.0)
        self.assertEqual(len(weights), 8)
        self.assertTrue(np.all(weights[1:] > weights[:-1]))
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=6)

    def test_compute_influence_scores_returns_positive_components(self) -> None:
        x1 = np.linspace(-1.0, 1.0, 20)
        x2 = np.sin(np.linspace(0.0, 3.0, 20))
        X = np.column_stack([np.ones(20), x1, x2])
        beta0 = np.array([0.5, 1.2, -0.4])
        y = X @ beta0
        y[-1] += 4.0

        score, recency, parts = sp._compute_influence_scores(
            X,
            y,
            stage1_params=np.array([0.4, 1.0, -0.3]),
            leverage_weight=0.25,
            residual_weight=0.4,
            recency_weight=0.25,
            regime_weight=0.1,
            decay_lambda=4.0,
            regime_window=5,
        )
        self.assertEqual(len(score), 20)
        self.assertEqual(len(recency), 20)
        self.assertTrue(np.all(score > 0))
        self.assertTrue(np.all(recency > 0))
        for vals in parts.values():
            self.assertTrue(np.all(vals > 0))

    def test_time_stratified_influence_sketch_covers_each_stratum(self) -> None:
        scores = np.linspace(0.5, 2.0, 20)
        idx, weights = sp._time_stratified_influence_sketch(
            scores,
            rho=0.4,
            seed=42,
            ticker="AAPL",
            n_strata=4,
            uniform_mix=0.02,
        )
        strata = sp.sketch2._make_time_strata(20, 4)
        self.assertEqual(len(idx), 8)
        self.assertEqual(len(weights), 8)
        self.assertTrue(np.all(weights > 0))
        for chunk in strata:
            chunk_set = set(chunk.tolist())
            self.assertTrue(any(int(i) in chunk_set for i in idx))

    def test_fit_weighted_huber_ridge_handles_outlier(self) -> None:
        x = np.linspace(-2.0, 2.0, 31)
        X = np.column_stack([np.ones(len(x)), x])
        y = 1.0 + (1.8 * x)
        y[-1] += 15.0
        params = sp._fit_weighted_huber_ridge_params(
            X,
            y,
            sample_weight=np.ones(len(y)),
            ridge_alpha=1e-4,
        )
        self.assertAlmostEqual(float(params[0]), 1.0, places=1)
        self.assertAlmostEqual(float(params[1]), 1.8, places=1)

    def test_fit_bagged_sketch3_params_returns_expected_shape(self) -> None:
        idx = pd.date_range("2020-01-01", periods=50, freq="D")
        mkt = np.linspace(-1.0, 1.0, 50)
        smb = np.sin(np.linspace(0.0, 2.0, 50))
        hml = np.cos(np.linspace(0.0, 1.0, 50))
        X = np.column_stack([np.ones(len(idx)), mkt, smb, hml])
        y = 0.05 + (1.1 * mkt) + (0.2 * smb) - (0.15 * hml)

        params = sp._fit_bagged_sketch3_params(
            X,
            y,
            rho=0.3,
            seed=42,
            ticker="TEST",
            n_strata=5,
            uniform_mix=0.02,
            stage1_method="ols",
            stage1_rho=0.15,
            leverage_weight=0.25,
            residual_weight=0.40,
            recency_weight=0.25,
            regime_weight=0.10,
            decay_lambda=4.0,
            regime_window=10,
            ridge_alpha=1e-4,
            bagging_rounds=3,
            bagging_agg="mean",
        )
        self.assertEqual(params.shape, (4,))

    def test_fit_one_ticker_sketch3_returns_row(self) -> None:
        idx = pd.date_range("2020-01-01", periods=80, freq="D")
        mkt = np.linspace(-1.0, 1.0, 80)
        smb = np.sin(np.linspace(0.0, 3.0, 80))
        hml = np.cos(np.linspace(0.0, 2.0, 80))
        rf = np.full(80, 0.02)
        y = 0.08 + (1.2 * mkt) + (0.3 * smb) - (0.2 * hml)
        y[-5:] += np.array([0.0, 0.1, -0.05, 0.2, -0.1])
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
            method="sketch3_rlm",
            rho=0.3,
            seed=42,
            n_strata=6,
            uniform_mix=0.02,
            stage1_method="ols",
            stage1_rho=0.15,
            leverage_weight=0.25,
            residual_weight=0.40,
            recency_weight=0.25,
            regime_weight=0.10,
            decay_lambda=4.0,
            regime_window=10,
            ridge_alpha=1e-4,
            bagging_rounds=3,
            bagging_agg="mean",
        )
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row.method, "sketch3_rlm")
        self.assertEqual(row.nobs_train, 64)
        self.assertEqual(row.nobs_test, 16)


if __name__ == "__main__":
    unittest.main()
