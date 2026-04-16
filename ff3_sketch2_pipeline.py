from __future__ import annotations

import argparse
import datetime as dt
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

import ff3_pipeline as base


def _method_id(method: str, rho: float) -> str:
    if method == "sketch2_rlm":
        return f"{method}_rho_{rho:.3f}".replace(".", "p")
    return method


def _make_time_strata(n_rows: int, n_strata: int) -> list[np.ndarray]:
    if n_rows <= 0:
        return []
    n_eff = max(1, min(int(n_strata), n_rows))
    return [chunk for chunk in np.array_split(np.arange(n_rows, dtype=int), n_eff) if len(chunk) > 0]


def _allocate_proportional_budget(lengths: np.ndarray, total: int) -> np.ndarray:
    lens = np.asarray(lengths, dtype=int)
    if lens.ndim != 1 or lens.size == 0:
        raise ValueError("lengths must be a non-empty 1D array.")
    if total <= 0 or total > int(lens.sum()):
        raise ValueError("total must be in [1, sum(lengths)].")
    if total < lens.size:
        raise ValueError("total must be at least the number of strata.")

    target = total * (lens / float(lens.sum()))
    alloc = np.floor(target).astype(int)
    alloc = np.maximum(alloc, 1)
    alloc = np.minimum(alloc, lens)

    while int(alloc.sum()) > total:
        reducible = np.where(alloc > 1)[0]
        if reducible.size == 0:
            break
        surplus = alloc.astype(float) - target
        pick = reducible[int(np.argmax(surplus[reducible]))]
        alloc[pick] -= 1

    while int(alloc.sum()) < total:
        addable = np.where(alloc < lens)[0]
        if addable.size == 0:
            break
        deficit = target - alloc.astype(float)
        pick = addable[int(np.argmax(deficit[addable]))]
        alloc[pick] += 1

    if int(alloc.sum()) != total:
        raise RuntimeError("Failed to allocate the requested sketch budget.")
    return alloc


def _compute_leverage_scores(X: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X must be a non-empty 2D array.")

    xtx = X.T @ X
    scale = float(np.trace(xtx))
    ridge_term = ridge * (scale / max(1, X.shape[1]) if scale > 0 else 1.0)
    gram = xtx + ridge_term * np.eye(X.shape[1], dtype=float)
    gram_inv = np.linalg.pinv(gram)
    lev = np.einsum("ij,jk,ik->i", X, gram_inv, X)
    lev = np.clip(np.asarray(lev, dtype=float), 0.0, None)
    if not np.all(np.isfinite(lev)) or float(lev.sum()) <= 0.0:
        lev = np.ones(X.shape[0], dtype=float)
    return lev


def _time_stratified_leverage_sketch(
    X: np.ndarray,
    rho: float,
    seed: int,
    ticker: str,
    n_strata: int = 8,
    uniform_mix: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    n_rows = int(X.shape[0])
    m = max(X.shape[1], int(math.floor(float(rho) * n_rows)))
    m = min(m, n_rows)
    strata = _make_time_strata(n_rows, min(n_strata, m))
    lengths = np.asarray([len(s) for s in strata], dtype=int)
    alloc = _allocate_proportional_budget(lengths, total=m)

    rng = np.random.default_rng(base._ticker_seed(int(seed), ticker))
    sampled_idx: list[np.ndarray] = []
    sampled_weight: list[np.ndarray] = []
    mix = float(min(max(uniform_mix, 0.0), 0.5))

    for stratum_idx, k in zip(strata, alloc):
        Xs = X[stratum_idx]
        lev = _compute_leverage_scores(Xs)
        probs = lev / float(lev.sum())
        probs = ((1.0 - mix) * probs) + (mix / len(probs))
        probs = probs / float(probs.sum())

        chosen_local = rng.choice(len(stratum_idx), size=int(k), replace=False, p=probs)
        chosen_global = stratum_idx[chosen_local]
        reweight = 1.0 / (float(k) * probs[chosen_local])
        sampled_idx.append(chosen_global.astype(int))
        sampled_weight.append(np.asarray(reweight, dtype=float))

    idx = np.concatenate(sampled_idx)
    weights = np.concatenate(sampled_weight)
    order = np.argsort(idx)
    return idx[order], weights[order]


def _solve_weighted_least_squares(X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray) -> np.ndarray:
    sw = np.sqrt(np.clip(np.asarray(sample_weight, dtype=float), 1e-12, None))
    Xw = np.asarray(X, dtype=float) * sw[:, None]
    yw = np.asarray(y, dtype=float) * sw
    params, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    return np.asarray(params, dtype=float)


def _robust_scale(resid: np.ndarray, sample_weight: np.ndarray) -> float:
    resid = np.asarray(resid, dtype=float)
    weights = np.clip(np.asarray(sample_weight, dtype=float), 1e-12, None)
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med)))
    scale = mad / 0.67448975 if mad > 0 else 0.0
    if not math.isfinite(scale) or scale <= 1e-12:
        scale = float(np.sqrt(np.average(resid * resid, weights=weights)))
    if not math.isfinite(scale) or scale <= 1e-12:
        scale = 1.0
    return scale


def _fit_weighted_huber_params(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    huber_t: float = 1.345,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    base_weight = np.clip(np.asarray(sample_weight, dtype=float), 1e-12, None)

    params = _solve_weighted_least_squares(X, y, base_weight)
    for _ in range(max_iter):
        resid = y - (X @ params)
        scale = _robust_scale(resid, base_weight)
        u = resid / scale
        huber_weight = np.ones_like(u)
        mask = np.abs(u) > huber_t
        huber_weight[mask] = huber_t / np.abs(u[mask])
        combined_weight = base_weight * huber_weight
        updated = _solve_weighted_least_squares(X, y, combined_weight)
        delta = float(np.linalg.norm(updated - params))
        ref = 1.0 + float(np.linalg.norm(params))
        params = updated
        if delta <= tol * ref:
            break
    return np.asarray(params, dtype=float)


def _fit_one_ticker(
    ticker: str,
    aligned: pd.DataFrame,
    method: str,
    rho: float,
    seed: int,
    n_strata: int,
    uniform_mix: float,
) -> base.ExperimentRow | None:
    train, test = base.split_time_ordered(aligned, train_frac=0.8)
    if train.empty or test.empty:
        return None

    y_train = (train["ret_pct"] - train["RF"]).to_numpy(dtype=float)
    y_test = (test["ret_pct"] - test["RF"]).to_numpy(dtype=float)
    X_train_raw = train[["Mkt-RF", "SMB", "HML"]].to_numpy(dtype=float)
    X_test_raw = test[["Mkt-RF", "SMB", "HML"]].to_numpy(dtype=float)
    X_train = np.column_stack([np.ones(len(train), dtype=float), X_train_raw])
    X_test = np.column_stack([np.ones(len(test), dtype=float), X_test_raw])

    start_t = time.perf_counter()
    if method == "ols":
        params = base._fit_ols_params(X_train, y_train)
    elif method == "rlm":
        params = base._fit_rlm_params(X_train, y_train)
    elif method == "sketch2_rlm":
        idx, sample_weight = _time_stratified_leverage_sketch(
            X_train,
            rho=rho,
            seed=seed,
            ticker=ticker,
            n_strata=n_strata,
            uniform_mix=uniform_mix,
        )
        params = _fit_weighted_huber_params(X_train[idx], y_train[idx], sample_weight=sample_weight)
    else:
        raise ValueError(f"Unknown method: {method}")
    fit_seconds = float(time.perf_counter() - start_t)

    yhat_train = X_train @ params
    yhat_test = X_test @ params

    return base.ExperimentRow(
        ticker=ticker,
        start=str(aligned.index.min().date()),
        end=str(aligned.index.max().date()),
        nobs_train=int(len(train)),
        nobs_test=int(len(test)),
        alpha=float(params[0]),
        beta_mkt=float(params[1]),
        beta_smb=float(params[2]),
        beta_hml=float(params[3]),
        train_r2=base._r2_score(y_train, yhat_train),
        test_r2=base._r2_score(y_test, yhat_test),
        train_mse=base._mse(y_train, yhat_train),
        test_mse=base._mse(y_test, yhat_test),
        fit_seconds=fit_seconds,
        method=method,
        rho=float(rho),
    )


def run_experiment(
    tickers: list[str],
    prices: pd.DataFrame,
    factors: pd.DataFrame,
    method: str,
    rho: float,
    out_dir: Path,
    seed: int = 42,
    resume: bool = True,
    n_strata: int = 8,
    uniform_mix: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    effective_rho = float(rho if method == "sketch2_rlm" else 0.0)
    mid = _method_id(method, effective_rho)
    method_dir = out_dir / mid
    results_path = method_dir / "results.csv"
    failures_path = method_dir / "failures.csv"
    summary_path = method_dir / "summary.csv"

    if not resume:
        for path in [results_path, failures_path, summary_path]:
            if path.exists():
                path.unlink()

    done: set[str] = set()
    if resume and results_path.exists():
        prev = pd.read_csv(results_path)
        done = set(prev["ticker"].astype(str))

    loop_tickers = [base.canonicalize_ticker(t) for t in tickers if base.canonicalize_ticker(t) not in done]
    for i, ticker in enumerate(loop_tickers, start=1):
        aligned = base.align_stock_and_factors(ticker, prices, factors)
        if aligned.empty:
            base._append_failure_row(failures_path, ticker, "no_aligned_data")
            continue
        try:
            row = _fit_one_ticker(
                ticker=ticker,
                aligned=aligned,
                method=method,
                rho=effective_rho,
                seed=seed,
                n_strata=n_strata,
                uniform_mix=uniform_mix,
            )
            if row is None:
                base._append_failure_row(failures_path, ticker, "insufficient_samples")
                continue
            base._append_row_to_csv(row, results_path)
        except Exception as exc:
            base._append_failure_row(failures_path, ticker, f"fit_error:{exc}")

        if i % 25 == 0 or i == len(loop_tickers):
            print(f"[{mid}] progress {i}/{len(loop_tickers)}")

    if results_path.exists():
        results_df = pd.read_csv(results_path)
    else:
        results_df = pd.DataFrame(columns=list(base.ExperimentRow.__dataclass_fields__.keys()))

    summary_obj = base.compute_summary(results_df, method=method, rho=effective_rho)
    summary_df = pd.DataFrame([summary_obj.__dict__])
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)
    return results_df, summary_df


def _run_experiment_cmd(args: argparse.Namespace) -> int:
    if args.method == "rlm" and base.sm is None:
        raise RuntimeError("statsmodels is required for method rlm. Install statsmodels and retry.")

    factors = base.load_ff3_factors(Path(args.factors).resolve())
    tickers = base._load_tickers_for_run(args)
    if not tickers:
        raise ValueError("No tickers found in tickers file.")

    end = args.end.strip() or dt.date.today().isoformat()
    prices = base._ensure_prices_for_tickers(
        tickers=tickers,
        prices_path=Path(args.prices_path).resolve(),
        start=args.start,
        end=end,
        chunk_size=args.chunk_size,
    )
    _, summary = run_experiment(
        tickers=tickers,
        prices=prices,
        factors=factors,
        method=args.method,
        rho=float(args.rho),
        out_dir=Path(args.out_dir).resolve(),
        seed=int(args.seed),
        resume=bool(args.resume),
        n_strata=int(args.strata),
        uniform_mix=float(args.uniform_mix),
    )

    print("\nExperiment summary")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:,.6f}"))
    return 0


def _run_all_cmd(args: argparse.Namespace) -> int:
    if base.sm is None:
        raise RuntimeError("statsmodels is required for run-all because it includes the RLM baseline.")

    factors = base.load_ff3_factors(Path(args.factors).resolve())
    tickers = base._load_tickers_for_run(args)
    if not tickers:
        raise ValueError("No tickers found in tickers file.")

    end = args.end.strip() or dt.date.today().isoformat()
    prices = base._ensure_prices_for_tickers(
        tickers=tickers,
        prices_path=Path(args.prices_path).resolve(),
        start=args.start,
        end=end,
        chunk_size=args.chunk_size,
    )
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    _, ols_summary = run_experiment(
        tickers=tickers,
        prices=prices,
        factors=factors,
        method="ols",
        rho=0.0,
        out_dir=out_dir,
        seed=int(args.seed),
        resume=bool(args.resume),
        n_strata=int(args.strata),
        uniform_mix=float(args.uniform_mix),
    )
    _, rlm_summary = run_experiment(
        tickers=tickers,
        prices=prices,
        factors=factors,
        method="rlm",
        rho=0.0,
        out_dir=out_dir,
        seed=int(args.seed),
        resume=bool(args.resume),
        n_strata=int(args.strata),
        uniform_mix=float(args.uniform_mix),
    )

    ols_total = float(ols_summary.iloc[0]["total_seconds"])
    rlm_total = float(rlm_summary.iloc[0]["total_seconds"])
    ols_result_path = out_dir / _method_id("ols", 0.0) / "results.csv"
    rlm_result_path = out_dir / _method_id("rlm", 0.0) / "results.csv"
    ols_results = pd.read_csv(ols_result_path) if ols_result_path.exists() else pd.DataFrame()
    rlm_results = pd.read_csv(rlm_result_path) if rlm_result_path.exists() else pd.DataFrame()

    summary_rows = [
        base.compute_summary(
            ols_results,
            method="ols",
            rho=0.0,
            ols_total_seconds=ols_total,
            rlm_total_seconds=rlm_total,
        ).__dict__,
        base.compute_summary(
            rlm_results,
            method="rlm",
            rho=0.0,
            ols_total_seconds=ols_total,
            rlm_total_seconds=rlm_total,
        ).__dict__,
    ]

    for rho in base.parse_rho_values(args.sketch_rhos):
        run_experiment(
            tickers=tickers,
            prices=prices,
            factors=factors,
            method="sketch2_rlm",
            rho=float(rho),
            out_dir=out_dir,
            seed=int(args.seed),
            resume=bool(args.resume),
            n_strata=int(args.strata),
            uniform_mix=float(args.uniform_mix),
        )
        result_path = out_dir / _method_id("sketch2_rlm", float(rho)) / "results.csv"
        results_df = pd.read_csv(result_path) if result_path.exists() else pd.DataFrame()
        summary_rows.append(
            base.compute_summary(
                results=results_df,
                method="sketch2_rlm",
                rho=float(rho),
                ols_total_seconds=ols_total,
                rlm_total_seconds=rlm_total,
            ).__dict__
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = out_dir / "all_methods_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\nAll methods summary")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:,.6f}"))
    print(f"\nSaved summary: {summary_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FF3 baseline + Sketch 2 pipeline with time-stratified leverage sampling and weighted Huber."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-universe", help="Delegate to the base pipeline universe builder.")
    build.add_argument("--candidate-csv", default="", help="Optional CSV path with ticker/symbol column.")
    build.add_argument("--top-n", type=int, default=1000, help="Number of selected stocks (default: 1000).")
    build.add_argument("--start", default="1900-01-01", help="Price download start date (YYYY-MM-DD).")
    build.add_argument("--end", default="", help="Price download end date (YYYY-MM-DD). Default: today.")
    build.add_argument("--chunk-size", type=int, default=100, help="yfinance batch size.")
    build.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "outputs" / "data"),
        help="Output directory for prices, metadata, and selected tickers.",
    )
    build.set_defaults(func=base._build_universe)

    exp = sub.add_parser("run-experiment", help="Run one method on selected tickers.")
    exp.add_argument("--method", required=True, choices=["ols", "rlm", "sketch2_rlm"])
    exp.add_argument("--rho", type=float, default=0.2, help="Sketch ratio for sketch2_rlm.")
    exp.add_argument("--strata", type=int, default=8, help="Number of contiguous time strata for sketch2.")
    exp.add_argument(
        "--uniform-mix",
        type=float,
        default=0.05,
        help="Uniform probability mixed into leverage sampling for stability.",
    )
    exp.add_argument(
        "--factors",
        default=str(Path(__file__).resolve().parent / "data" / "french_fama.csv"),
        help="Path to FF3 factor CSV.",
    )
    exp.add_argument(
        "--tickers-file",
        default=str(Path(__file__).resolve().parent / "outputs" / "data" / "selected_1000_tickers.csv"),
        help="Ticker list CSV.",
    )
    exp.add_argument(
        "--prices-path",
        default=str(Path(__file__).resolve().parent / "outputs" / "data" / "raw_prices.parquet"),
        help="Cached price file path (.parquet preferred, .csv fallback supported).",
    )
    exp.add_argument("--start", default="1900-01-01", help="Download start if cache missing.")
    exp.add_argument("--end", default="", help="Download end if cache missing (default: today).")
    exp.add_argument("--chunk-size", type=int, default=100, help="yfinance batch size for missing tickers.")
    exp.add_argument("--seed", type=int, default=42, help="Random seed.")
    exp.set_defaults(resume=True)
    exp.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Disable resume and re-run all tickers for the target method.",
    )
    exp.add_argument("--limit", type=int, default=0, help="Run only first N tickers (0 means all).")
    exp.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "outputs" / "experiments_sketch2"),
        help="Experiment output directory.",
    )
    exp.set_defaults(func=_run_experiment_cmd)

    all_cmd = sub.add_parser("run-all", help="Run OLS, RLM and Sketch 2 groups, then aggregate.")
    all_cmd.add_argument(
        "--factors",
        default=str(Path(__file__).resolve().parent / "data" / "french_fama.csv"),
        help="Path to FF3 factor CSV.",
    )
    all_cmd.add_argument(
        "--tickers-file",
        default=str(Path(__file__).resolve().parent / "outputs" / "data" / "selected_1000_tickers.csv"),
        help="Ticker list CSV.",
    )
    all_cmd.add_argument(
        "--prices-path",
        default=str(Path(__file__).resolve().parent / "outputs" / "data" / "raw_prices.parquet"),
        help="Cached price file path.",
    )
    all_cmd.add_argument("--start", default="1900-01-01", help="Download start if cache missing.")
    all_cmd.add_argument("--end", default="", help="Download end if cache missing (default: today).")
    all_cmd.add_argument("--chunk-size", type=int, default=100, help="yfinance batch size for missing tickers.")
    all_cmd.add_argument("--seed", type=int, default=42, help="Random seed.")
    all_cmd.add_argument("--strata", type=int, default=8, help="Number of contiguous time strata for sketch2.")
    all_cmd.add_argument(
        "--uniform-mix",
        type=float,
        default=0.05,
        help="Uniform probability mixed into leverage sampling for stability.",
    )
    all_cmd.set_defaults(resume=True)
    all_cmd.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Disable resume and re-run all methods from scratch.",
    )
    all_cmd.add_argument("--limit", type=int, default=0, help="Run only first N tickers (0 means all).")
    all_cmd.add_argument("--sketch-rhos", default="0.1,0.2,0.3,0.5", help="Comma-separated sketch ratios.")
    all_cmd.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "outputs" / "experiments_sketch2"),
        help="Experiment output directory.",
    )
    all_cmd.set_defaults(func=_run_all_cmd)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
