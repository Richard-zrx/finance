from __future__ import annotations

import argparse
import datetime as dt
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

import ff3_pipeline as base
import ff3_sketch2_pipeline as sketch2


def _method_id(method: str, rho: float) -> str:
    if method == "sketch3_rlm":
        return f"{method}_rho_{rho:.3f}".replace(".", "p")
    return method


def _normalize_positive_scores(values: np.ndarray, floor: float = 1e-9) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = np.clip(arr, 0.0, None)
    if float(arr.sum()) <= 0.0:
        arr = np.ones_like(arr, dtype=float)
    mean_val = float(arr.mean())
    if mean_val <= 0.0 or not math.isfinite(mean_val):
        return np.ones_like(arr, dtype=float)
    arr = arr / mean_val
    return np.clip(arr, floor, None)


def _compute_recency_weights(n_rows: int, decay_lambda: float) -> np.ndarray:
    if n_rows <= 0:
        return np.asarray([], dtype=float)
    if n_rows == 1:
        return np.ones(1, dtype=float)
    t = np.linspace(0.0, 1.0, n_rows, dtype=float)
    weights = np.exp(float(decay_lambda) * t)
    return _normalize_positive_scores(weights)


def _compute_regime_scores(values: np.ndarray, window: int = 21) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return np.asarray([], dtype=float)
    window_eff = max(3, min(int(window), arr.size))
    s = pd.Series(arr)
    regime = s.rolling(window_eff, min_periods=max(3, window_eff // 3)).std()
    fallback = float(np.std(arr)) if arr.size > 1 else 1.0
    fallback = fallback if fallback > 1e-12 else 1.0
    regime = regime.bfill().ffill().fillna(fallback)
    return _normalize_positive_scores(regime.to_numpy(dtype=float))


def _solve_weighted_ridge(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    ridge_alpha: float,
) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    sw = np.sqrt(np.clip(np.asarray(sample_weight, dtype=float), 1e-12, None))
    Xw = X * sw[:, None]
    yw = y * sw
    gram = Xw.T @ Xw
    rhs = Xw.T @ yw

    penalty = np.eye(X.shape[1], dtype=float)
    penalty[0, 0] = 0.0
    gram = gram + (float(ridge_alpha) * penalty)
    params = np.linalg.pinv(gram) @ rhs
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


def _fit_weighted_huber_ridge_params(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    ridge_alpha: float = 1e-4,
    huber_t: float = 1.345,
    max_iter: int = 60,
    tol: float = 1e-8,
) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    base_weight = np.clip(np.asarray(sample_weight, dtype=float), 1e-12, None)

    params = _solve_weighted_ridge(X, y, base_weight, ridge_alpha=ridge_alpha)
    for _ in range(max_iter):
        resid = y - (X @ params)
        scale = _robust_scale(resid, base_weight)
        u = resid / scale
        huber_weight = np.ones_like(u)
        mask = np.abs(u) > huber_t
        huber_weight[mask] = huber_t / np.abs(u[mask])
        combined_weight = base_weight * huber_weight
        updated = _solve_weighted_ridge(X, y, combined_weight, ridge_alpha=ridge_alpha)
        delta = float(np.linalg.norm(updated - params))
        ref = 1.0 + float(np.linalg.norm(params))
        params = updated
        if delta <= tol * ref:
            break
    return np.asarray(params, dtype=float)


def _fit_stage1_params(
    X: np.ndarray,
    y: np.ndarray,
    stage1_method: str,
    stage1_rho: float,
    seed: int,
    ticker: str,
    n_strata: int,
    uniform_mix: float,
) -> np.ndarray:
    if stage1_method == "ols":
        return base._fit_ols_params(X, y)
    if stage1_method == "sketch2":
        idx, sample_weight = sketch2._time_stratified_leverage_sketch(
            X,
            rho=stage1_rho,
            seed=seed,
            ticker=ticker,
            n_strata=n_strata,
            uniform_mix=uniform_mix,
        )
        return sketch2._fit_weighted_huber_params(X[idx], y[idx], sample_weight=sample_weight)
    raise ValueError(f"Unknown stage1 method: {stage1_method}")


def _compute_influence_scores(
    X: np.ndarray,
    y: np.ndarray,
    stage1_params: np.ndarray,
    leverage_weight: float,
    residual_weight: float,
    recency_weight: float,
    regime_weight: float,
    decay_lambda: float,
    regime_window: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    leverage = _normalize_positive_scores(sketch2._compute_leverage_scores(X))
    resid = np.abs(np.asarray(y, dtype=float) - (np.asarray(X, dtype=float) @ np.asarray(stage1_params, dtype=float)))
    residual = _normalize_positive_scores(resid)
    recency = _compute_recency_weights(len(y), decay_lambda=decay_lambda)
    regime = _compute_regime_scores(resid, window=regime_window)

    score = (
        float(leverage_weight) * leverage
        + float(residual_weight) * residual
        + float(recency_weight) * recency
        + float(regime_weight) * regime
    )
    score = _normalize_positive_scores(score)
    return score, recency, {
        "leverage": leverage,
        "residual": residual,
        "recency": recency,
        "regime": regime,
    }


def _time_stratified_influence_sketch(
    scores: np.ndarray,
    rho: float,
    seed: int,
    ticker: str,
    n_strata: int = 8,
    uniform_mix: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    scores = _normalize_positive_scores(scores)
    n_rows = int(len(scores))
    m = max(4, int(math.floor(float(rho) * n_rows)))
    m = min(m, n_rows)
    strata = sketch2._make_time_strata(n_rows, min(int(n_strata), m))
    lengths = np.asarray([len(s) for s in strata], dtype=int)
    alloc = sketch2._allocate_proportional_budget(lengths, total=m)

    rng = np.random.default_rng(base._ticker_seed(int(seed), ticker))
    mix = float(min(max(uniform_mix, 0.0), 0.5))
    sampled_idx: list[np.ndarray] = []
    sampled_weight: list[np.ndarray] = []

    for stratum_idx, k in zip(strata, alloc):
        local_scores = scores[stratum_idx]
        probs = local_scores / float(local_scores.sum())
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


def _combine_selected_weights(
    idx: np.ndarray,
    sampling_weight: np.ndarray,
    recency_weight_full: np.ndarray,
) -> np.ndarray:
    combined = np.asarray(sampling_weight, dtype=float) * np.asarray(recency_weight_full, dtype=float)[idx]
    return _normalize_positive_scores(combined)


def _aggregate_params(params_list: list[np.ndarray], agg: str) -> np.ndarray:
    if not params_list:
        raise ValueError("params_list must be non-empty.")
    stack = np.vstack(params_list)
    if agg == "mean":
        return np.asarray(stack.mean(axis=0), dtype=float)
    if agg == "median":
        return np.asarray(np.median(stack, axis=0), dtype=float)
    raise ValueError(f"Unknown aggregation: {agg}")


def _fit_bagged_sketch3_params(
    X: np.ndarray,
    y: np.ndarray,
    rho: float,
    seed: int,
    ticker: str,
    n_strata: int,
    uniform_mix: float,
    stage1_method: str,
    stage1_rho: float,
    leverage_weight: float,
    residual_weight: float,
    recency_weight: float,
    regime_weight: float,
    decay_lambda: float,
    regime_window: int,
    ridge_alpha: float,
    bagging_rounds: int,
    bagging_agg: str,
) -> np.ndarray:
    rounds = max(1, int(bagging_rounds))
    params_list: list[np.ndarray] = []
    shared_score: np.ndarray | None = None
    shared_recency_full: np.ndarray | None = None

    # With the default OLS warm start, stage1 and influence scores are deterministic
    # for a ticker, so recomputing them in every bagging round is wasted work.
    if stage1_method == "ols":
        stage1_params = _fit_stage1_params(
            X,
            y,
            stage1_method=stage1_method,
            stage1_rho=stage1_rho,
            seed=seed,
            ticker=ticker,
            n_strata=n_strata,
            uniform_mix=uniform_mix,
        )
        shared_score, shared_recency_full, _ = _compute_influence_scores(
            X,
            y,
            stage1_params=stage1_params,
            leverage_weight=leverage_weight,
            residual_weight=residual_weight,
            recency_weight=recency_weight,
            regime_weight=regime_weight,
            decay_lambda=decay_lambda,
            regime_window=regime_window,
        )

    for round_idx in range(rounds):
        round_seed = int(seed) + (7919 * round_idx)
        if shared_score is None or shared_recency_full is None:
            stage1_params = _fit_stage1_params(
                X,
                y,
                stage1_method=stage1_method,
                stage1_rho=stage1_rho,
                seed=round_seed,
                ticker=ticker,
                n_strata=n_strata,
                uniform_mix=uniform_mix,
            )
            score, recency_full, _ = _compute_influence_scores(
                X,
                y,
                stage1_params=stage1_params,
                leverage_weight=leverage_weight,
                residual_weight=residual_weight,
                recency_weight=recency_weight,
                regime_weight=regime_weight,
                decay_lambda=decay_lambda,
                regime_window=regime_window,
            )
        else:
            score = shared_score
            recency_full = shared_recency_full
        idx, sampling_weight = _time_stratified_influence_sketch(
            score,
            rho=rho,
            seed=round_seed,
            ticker=ticker,
            n_strata=n_strata,
            uniform_mix=uniform_mix,
        )
        fit_weight = _combine_selected_weights(idx, sampling_weight, recency_full)
        params = _fit_weighted_huber_ridge_params(
            X[idx],
            y[idx],
            sample_weight=fit_weight,
            ridge_alpha=ridge_alpha,
        )
        params_list.append(np.asarray(params, dtype=float))

    return _aggregate_params(params_list, agg=bagging_agg)


def _fit_one_ticker(
    ticker: str,
    aligned: pd.DataFrame,
    method: str,
    rho: float,
    seed: int,
    n_strata: int,
    uniform_mix: float,
    stage1_method: str,
    stage1_rho: float,
    leverage_weight: float,
    residual_weight: float,
    recency_weight: float,
    regime_weight: float,
    decay_lambda: float,
    regime_window: int,
    ridge_alpha: float,
    bagging_rounds: int,
    bagging_agg: str,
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
    elif method == "sketch3_rlm":
        params = _fit_bagged_sketch3_params(
            X_train,
            y_train,
            rho=rho,
            seed=seed,
            ticker=ticker,
            n_strata=n_strata,
            uniform_mix=uniform_mix,
            stage1_method=stage1_method,
            stage1_rho=stage1_rho,
            leverage_weight=leverage_weight,
            residual_weight=residual_weight,
            recency_weight=recency_weight,
            regime_weight=regime_weight,
            decay_lambda=decay_lambda,
            regime_window=regime_window,
            ridge_alpha=ridge_alpha,
            bagging_rounds=bagging_rounds,
            bagging_agg=bagging_agg,
        )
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
    uniform_mix: float = 0.02,
    stage1_method: str = "ols",
    stage1_rho: float = 0.15,
    leverage_weight: float = 0.25,
    residual_weight: float = 0.40,
    recency_weight: float = 0.25,
    regime_weight: float = 0.10,
    decay_lambda: float = 4.0,
    regime_window: int = 21,
    ridge_alpha: float = 1e-4,
    bagging_rounds: int = 5,
    bagging_agg: str = "mean",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    effective_rho = float(rho if method == "sketch3_rlm" else 0.0)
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
                stage1_method=stage1_method,
                stage1_rho=stage1_rho,
                leverage_weight=leverage_weight,
                residual_weight=residual_weight,
                recency_weight=recency_weight,
                regime_weight=regime_weight,
                decay_lambda=decay_lambda,
                regime_window=regime_window,
                ridge_alpha=ridge_alpha,
                bagging_rounds=bagging_rounds,
                bagging_agg=bagging_agg,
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
        stage1_method=str(args.stage1_method),
        stage1_rho=float(args.stage1_rho),
        leverage_weight=float(args.leverage_weight),
        residual_weight=float(args.residual_weight),
        recency_weight=float(args.recency_weight),
        regime_weight=float(args.regime_weight),
        decay_lambda=float(args.decay_lambda),
        regime_window=int(args.regime_window),
        ridge_alpha=float(args.ridge_alpha),
        bagging_rounds=int(args.bagging_rounds),
        bagging_agg=str(args.bagging_agg),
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

    common_kwargs = dict(
        seed=int(args.seed),
        resume=bool(args.resume),
        n_strata=int(args.strata),
        uniform_mix=float(args.uniform_mix),
        stage1_method=str(args.stage1_method),
        stage1_rho=float(args.stage1_rho),
        leverage_weight=float(args.leverage_weight),
        residual_weight=float(args.residual_weight),
        recency_weight=float(args.recency_weight),
        regime_weight=float(args.regime_weight),
        decay_lambda=float(args.decay_lambda),
        regime_window=int(args.regime_window),
        ridge_alpha=float(args.ridge_alpha),
        bagging_rounds=int(args.bagging_rounds),
        bagging_agg=str(args.bagging_agg),
    )

    _, ols_summary = run_experiment(
        tickers=tickers,
        prices=prices,
        factors=factors,
        method="ols",
        rho=0.0,
        out_dir=out_dir,
        **common_kwargs,
    )
    _, rlm_summary = run_experiment(
        tickers=tickers,
        prices=prices,
        factors=factors,
        method="rlm",
        rho=0.0,
        out_dir=out_dir,
        **common_kwargs,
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
            method="sketch3_rlm",
            rho=float(rho),
            out_dir=out_dir,
            **common_kwargs,
        )
        result_path = out_dir / _method_id("sketch3_rlm", float(rho)) / "results.csv"
        results_df = pd.read_csv(result_path) if result_path.exists() else pd.DataFrame()
        summary_rows.append(
            base.compute_summary(
                results=results_df,
                method="sketch3_rlm",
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
        description="FF3 Sketch 3 pipeline: influence sampling + recency weighting + weighted Huber ridge + bagging."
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
    exp.add_argument("--method", required=True, choices=["ols", "rlm", "sketch3_rlm"])
    exp.add_argument("--rho", type=float, default=0.3, help="Sketch ratio for sketch3_rlm.")
    exp.add_argument("--strata", type=int, default=8, help="Number of contiguous time strata.")
    exp.add_argument("--uniform-mix", type=float, default=0.02, help="Uniform mix added to sampling probabilities.")
    exp.add_argument("--stage1-method", choices=["ols", "sketch2"], default="ols", help="Warm-start method.")
    exp.add_argument("--stage1-rho", type=float, default=0.15, help="Sketch ratio used when stage1-method=sketch2.")
    exp.add_argument("--leverage-weight", type=float, default=0.25, help="Influence score weight for leverage.")
    exp.add_argument("--residual-weight", type=float, default=0.40, help="Influence score weight for residual size.")
    exp.add_argument("--recency-weight", type=float, default=0.25, help="Influence score weight for recency.")
    exp.add_argument("--regime-weight", type=float, default=0.10, help="Influence score weight for regime volatility.")
    exp.add_argument("--decay-lambda", type=float, default=4.0, help="Recency exponential decay strength.")
    exp.add_argument("--regime-window", type=int, default=21, help="Rolling window for regime volatility score.")
    exp.add_argument("--ridge-alpha", type=float, default=1e-4, help="Ridge penalty for weighted Huber fit.")
    exp.add_argument("--bagging-rounds", type=int, default=5, help="Number of sketch bagging rounds.")
    exp.add_argument("--bagging-agg", choices=["mean", "median"], default="mean", help="Aggregation for bagged coefficients.")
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
        default=str(Path(__file__).resolve().parent / "outputs" / "experiments_sketch3"),
        help="Experiment output directory.",
    )
    exp.set_defaults(func=_run_experiment_cmd)

    all_cmd = sub.add_parser("run-all", help="Run OLS, RLM and Sketch 3 groups, then aggregate.")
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
    all_cmd.add_argument("--strata", type=int, default=8, help="Number of contiguous time strata.")
    all_cmd.add_argument("--uniform-mix", type=float, default=0.02, help="Uniform mix added to sampling probabilities.")
    all_cmd.add_argument("--stage1-method", choices=["ols", "sketch2"], default="ols", help="Warm-start method.")
    all_cmd.add_argument("--stage1-rho", type=float, default=0.15, help="Sketch ratio used when stage1-method=sketch2.")
    all_cmd.add_argument("--leverage-weight", type=float, default=0.25, help="Influence score weight for leverage.")
    all_cmd.add_argument("--residual-weight", type=float, default=0.40, help="Influence score weight for residual size.")
    all_cmd.add_argument("--recency-weight", type=float, default=0.25, help="Influence score weight for recency.")
    all_cmd.add_argument("--regime-weight", type=float, default=0.10, help="Influence score weight for regime volatility.")
    all_cmd.add_argument("--decay-lambda", type=float, default=4.0, help="Recency exponential decay strength.")
    all_cmd.add_argument("--regime-window", type=int, default=21, help="Rolling window for regime volatility score.")
    all_cmd.add_argument("--ridge-alpha", type=float, default=1e-4, help="Ridge penalty for weighted Huber fit.")
    all_cmd.add_argument("--bagging-rounds", type=int, default=5, help="Number of sketch bagging rounds.")
    all_cmd.add_argument("--bagging-agg", choices=["mean", "median"], default="mean", help="Aggregation for bagged coefficients.")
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
        default=str(Path(__file__).resolve().parent / "outputs" / "experiments_sketch3"),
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
