from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import ff3_pipeline as fp


class TestFF3Pipeline(unittest.TestCase):
    def test_normalize_method_name_alias(self) -> None:
        self.assertEqual(fp._normalize_method_name("sketch_rlm"), "m_sketch_huber")
        self.assertEqual(fp._normalize_method_name("m_sketch_huber"), "m_sketch_huber")

    def test_split_time_ordered_80_20(self) -> None:
        idx = pd.date_range("2020-01-01", periods=10, freq="D")
        df = pd.DataFrame({"x": np.arange(10)}, index=idx)
        train, test = fp.split_time_ordered(df, train_frac=0.8)
        self.assertEqual(len(train), 8)
        self.assertEqual(len(test), 2)
        self.assertLess(train.index.max(), test.index.min())

    def test_sketch_indices_min_rows(self) -> None:
        idx = fp._sketch_indices(n_train=20, rho=0.1, seed=42, ticker="AAPL")
        self.assertEqual(len(idx), 4)  # max(4, floor(0.1*20))
        self.assertTrue(np.all(idx[:-1] <= idx[1:]))

    def test_load_ff3_factors_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "french_fama.csv"
            pd.DataFrame(
                {
                    "Date": [20200101, 20200102, 20200103],
                    "Mkt-RF": [0.1, 0.2, 0.0],
                    "SMB": [0.0, 0.1, -0.1],
                    "HML": [0.2, 0.1, 0.0],
                    "RF": [0.01, 0.01, 0.01],
                }
            ).to_csv(p, index=False)
            factors = fp.load_ff3_factors(p)
            self.assertEqual(list(factors.columns), fp.EXPECTED_FACTOR_COLUMNS)
            self.assertEqual(len(factors), 3)

    def test_compute_summary_speedup(self) -> None:
        df = pd.DataFrame(
            [
                {"test_r2": 0.1, "test_mse": 1.0, "fit_seconds": 2.0},
                {"test_r2": 0.3, "test_mse": 3.0, "fit_seconds": 2.0},
            ]
        )
        s = fp.compute_summary(df, method="sketch_rlm", rho=0.2, ols_total_seconds=8.0, rlm_total_seconds=10.0)
        self.assertAlmostEqual(s.mean_test_r2, 0.2)
        self.assertAlmostEqual(s.mean_test_mse, 2.0)
        self.assertAlmostEqual(s.total_seconds, 4.0)
        self.assertAlmostEqual(s.speedup_vs_ols, 2.0)
        self.assertAlmostEqual(s.speedup_vs_rlm, 2.5)

    def test_build_m_sketch_is_reproducible(self) -> None:
        X = np.column_stack([np.ones(20), np.linspace(-1.0, 1.0, 20)])
        y = np.linspace(0.0, 2.0, 20)
        init = np.array([0.1, 0.2])
        cfg = fp._resolve_m_sketch_config(n_train=20, rho=0.3, X=X, y=y, init_params=init)
        s1 = fp._build_m_sketch(n_train=20, config=cfg, seed=7, ticker="AAPL")
        s2 = fp._build_m_sketch(n_train=20, config=cfg, seed=7, ticker="AAPL")
        np.testing.assert_array_equal(s1.levels, s2.levels)
        np.testing.assert_array_equal(s1.buckets, s2.buckets)
        np.testing.assert_array_equal(s1.signs, s2.signs)

    def test_apply_m_sketch_aggregates_rows(self) -> None:
        config = fp.MSketchConfig(
            rho=0.5,
            target_rows=4,
            branching_b=2,
            levels=2,
            buckets_per_level=2,
            beta=1.0,
            huber_tau=1.0,
            repetitions=1,
        )
        mapping = fp.MSketchMapping(
            config=config,
            levels=np.array([0, 0, 1], dtype=int),
            buckets=np.array([0, 1, 0], dtype=int),
            signs=np.array([1.0, -1.0, 1.0], dtype=float),
        )
        X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=float)
        y = np.array([1.0, 2.0, 3.0], dtype=float)
        sketch_X, sketch_y, sketch_w = fp._apply_m_sketch(X, y, mapping)
        np.testing.assert_allclose(
            sketch_X,
            np.array([[1.0, 0.0], [0.0, -1.0], [1.0, 1.0]], dtype=float),
        )
        np.testing.assert_allclose(sketch_y, np.array([1.0, -2.0, 3.0], dtype=float))
        np.testing.assert_allclose(sketch_w, np.array([1.0, 1.0, 2.0], dtype=float))

    def test_fit_m_sketch_huber_params_returns_finite_vector(self) -> None:
        if fp.scipy_optimize is None:
            self.skipTest("scipy not available")

        rng = np.random.default_rng(123)
        n = 60
        X_raw = rng.normal(size=(n, 3))
        X = np.column_stack([np.ones(n), X_raw])
        beta = np.array([0.25, 1.2, -0.5, 0.8], dtype=float)
        y = X @ beta + rng.normal(scale=0.05, size=n)
        y[5] += 3.0  # include one outlier so the Huber objective is exercised
        params = fp._fit_m_sketch_huber_params(X, y, rho=0.3, seed=11, ticker="MSFT")
        self.assertEqual(params.shape, (4,))
        self.assertTrue(np.all(np.isfinite(params)))

    def test_prepare_summary_for_plot_order(self) -> None:
        df = pd.DataFrame(
            [
                {"method": "m_sketch_huber", "rho": 0.3},
                {"method": "rlm", "rho": 0.0},
                {"method": "m_sketch_huber", "rho": 0.1},
                {"method": "ols", "rho": 0.0},
            ]
        )
        out = fp._prepare_summary_for_plot(df)
        pairs = list(zip(out["method"].tolist(), out["rho"].tolist()))
        self.assertEqual(
            pairs,
            [("ols", 0.0), ("rlm", 0.0), ("m_sketch_huber", 0.1), ("m_sketch_huber", 0.3)],
        )

    def test_compute_zoom_limits_with_min_padding(self) -> None:
        vals = pd.Series([0.38, 0.3802, 0.3801])
        low, high = fp._compute_zoom_limits(vals, min_padding=0.001, pad_ratio=0.15)
        self.assertLess(low, vals.min())
        self.assertGreater(high, vals.max())
        self.assertGreaterEqual(high - low, 0.002)


if __name__ == "__main__":
    unittest.main()
