from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import ff3_pipeline as fp


class TestFF3Pipeline(unittest.TestCase):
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

    def test_prepare_summary_for_plot_order(self) -> None:
        df = pd.DataFrame(
            [
                {"method": "sketch_rlm", "rho": 0.3},
                {"method": "rlm", "rho": 0.0},
                {"method": "sketch_rlm", "rho": 0.1},
                {"method": "ols", "rho": 0.0},
            ]
        )
        out = fp._prepare_summary_for_plot(df)
        pairs = list(zip(out["method"].tolist(), out["rho"].tolist()))
        self.assertEqual(
            pairs,
            [("ols", 0.0), ("rlm", 0.0), ("sketch_rlm", 0.1), ("sketch_rlm", 0.3)],
        )

    def test_compute_zoom_limits_with_min_padding(self) -> None:
        vals = pd.Series([0.38, 0.3802, 0.3801])
        low, high = fp._compute_zoom_limits(vals, min_padding=0.001, pad_ratio=0.15)
        self.assertLess(low, vals.min())
        self.assertGreater(high, vals.max())
        self.assertGreaterEqual(high - low, 0.002)


if __name__ == "__main__":
    unittest.main()
