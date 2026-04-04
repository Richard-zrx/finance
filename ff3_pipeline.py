from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
try:
    import yfinance as yf
except Exception:  # pragma: no cover
    yf = None  # type: ignore

try:
    import matplotlib.pyplot as plt  # type: ignore
except Exception:  # pragma: no cover
    plt = None  # type: ignore

try:
    import statsmodels.api as sm  # type: ignore
except Exception:  # pragma: no cover
    sm = None  # type: ignore


EXPECTED_FACTOR_COLUMNS = ["Mkt-RF", "SMB", "HML", "RF"]
SP1500_WIKI_SOURCES = {
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "sp600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
}
WEB_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


@dataclass(frozen=True)
class ExperimentRow:
    ticker: str
    start: str
    end: str
    nobs_train: int
    nobs_test: int
    alpha: float
    beta_mkt: float
    beta_smb: float
    beta_hml: float
    train_r2: float
    test_r2: float
    train_mse: float
    test_mse: float
    fit_seconds: float
    method: str
    rho: float


@dataclass(frozen=True)
class ExperimentSummary:
    method: str
    rho: float
    mean_test_r2: float
    median_test_r2: float
    mean_test_mse: float
    total_seconds: float
    speedup_vs_ols: float
    speedup_vs_rlm: float


def canonicalize_ticker(ticker: str) -> str:
    return ticker.strip().upper().replace(".", "-")


def parse_ticker_list(s: str) -> list[str]:
    return [canonicalize_ticker(x) for x in s.split(",") if x.strip()]


def load_tickers_from_csv(path: Path) -> list[str]:
    df = pd.read_csv(path)
    if df.empty:
        return []

    ticker_col = None
    for c in df.columns:
        if c.strip().lower() in {"ticker", "symbol"}:
            ticker_col = c
            break
    if ticker_col is None:
        ticker_col = df.columns[0]

    out = [canonicalize_ticker(str(x)) for x in df[ticker_col].dropna().astype(str)]
    return sorted(set(out))


def _pick_symbol_column(df: pd.DataFrame) -> str | None:
    candidates = {"symbol", "ticker", "ticker symbol", "security symbol"}
    for c in df.columns:
        if str(c).strip().lower() in candidates:
            return c
    return None


def _read_html_tables_with_user_agent(url: str) -> list[pd.DataFrame]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": WEB_USER_AGENT,
            "Accept-Language": "en-US,en;q=0.9",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()
        charset = resp.headers.get_content_charset() or "utf-8"
    html_text = raw.decode(charset, errors="replace")
    return pd.read_html(io.StringIO(html_text))


def fetch_sp1500_tickers() -> list[str]:
    all_tickers: set[str] = set()
    errors: list[str] = []

    for _, url in SP1500_WIKI_SOURCES.items():
        try:
            tables = _read_html_tables_with_user_agent(url)
        except urllib.error.HTTPError as e:
            errors.append(f"{url} -> HTTP {e.code}")
            continue
        except Exception as e:
            errors.append(f"{url} -> {e}")
            continue

        found = False
        for table in tables:
            symbol_col = _pick_symbol_column(table)
            if symbol_col is None:
                continue
            vals = table[symbol_col].dropna().astype(str).tolist()
            normalized = [canonicalize_ticker(x) for x in vals if str(x).strip()]
            all_tickers.update(normalized)
            found = True
            break
        if not found:
            errors.append(f"{url} -> ticker column not found")

    if len(all_tickers) < 1000:
        error_text = "; ".join(errors) if errors else "unknown error"
        raise RuntimeError(
            "Failed to fetch enough S&P 1500 constituents from Wikipedia. "
            f"Collected={len(all_tickers)}. Details: {error_text}. "
            "Workaround: provide a local candidate list via --candidate-csv."
        )
    return sorted(all_tickers)


def load_ff3_factors(path: Path) -> pd.DataFrame:
    factors = pd.read_csv(path)
    if factors.empty:
        raise ValueError(f"Factors file is empty: {path}")
    if len(factors.columns) < 5:
        raise ValueError(
            f"Unexpected factors file shape: {factors.shape}. Expected date + {EXPECTED_FACTOR_COLUMNS}."
        )

    date_col = factors.columns[0]
    factors = factors.rename(columns={date_col: "Date"})
    factors["Date"] = pd.to_datetime(factors["Date"].astype(str), format="%Y%m%d", errors="raise")

    missing = [c for c in EXPECTED_FACTOR_COLUMNS if c not in factors.columns]
    if missing:
        raise ValueError(f"Missing factor columns: {missing}. Found: {list(factors.columns)}")

    factors = factors[["Date"] + EXPECTED_FACTOR_COLUMNS].copy()
    factors[EXPECTED_FACTOR_COLUMNS] = factors[EXPECTED_FACTOR_COLUMNS].apply(pd.to_numeric, errors="coerce")
    factors = factors.dropna()
    if factors.empty:
        raise ValueError("No valid factor rows after numeric/date coercion.")

    factors = factors.set_index("Date").sort_index()
    return factors


def _extract_adj_close(download_result: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    if download_result.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))

    if isinstance(download_result.columns, pd.MultiIndex):
        level0 = set(download_result.columns.get_level_values(0))
        if "Adj Close" in level0:
            px = download_result["Adj Close"]
        elif "Close" in level0:
            px = download_result["Close"]
        else:
            return pd.DataFrame(index=download_result.index)
    else:
        series = download_result.get("Adj Close", download_result.get("Close"))
        if series is None:
            return pd.DataFrame(index=download_result.index)
        if isinstance(series, pd.Series):
            px = series.to_frame(name=tickers[0] if tickers else "TICKER")
        else:
            px = series

    if isinstance(px, pd.Series):
        px = px.to_frame(name=tickers[0] if tickers else "TICKER")
    px.index = pd.to_datetime(px.index.date)
    return px.sort_index()


def download_prices(
    tickers: Iterable[str],
    start: str,
    end: str,
    chunk_size: int = 100,
) -> pd.DataFrame:
    if yf is None:
        raise RuntimeError("yfinance is required for price download. Install yfinance and retry.")

    ticker_list = sorted(set(canonicalize_ticker(t) for t in tickers if str(t).strip()))
    if not ticker_list:
        return pd.DataFrame()

    out: list[pd.DataFrame] = []
    for i in range(0, len(ticker_list), chunk_size):
        batch = ticker_list[i : i + chunk_size]
        df = yf.download(
            tickers=batch,
            start=start,
            end=end,
            auto_adjust=False,
            progress=False,
            group_by="column",
            threads=True,
        )
        px = _extract_adj_close(df, batch)
        out.append(px)

    merged = pd.concat(out, axis=1) if out else pd.DataFrame()
    merged = merged.loc[:, ~merged.columns.duplicated()].sort_index()
    return merged


def _safe_write_parquet(df: pd.DataFrame, path: Path) -> Path:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
        return path
    except Exception:
        fallback = path.with_suffix(".csv")
        df.to_csv(fallback)
        return fallback


def load_prices_with_fallback(path: Path) -> pd.DataFrame:
    if not path.exists():
        csv_fallback = path.with_suffix(".csv")
        if csv_fallback.exists():
            path = csv_fallback
        else:
            raise FileNotFoundError(f"Prices file does not exist: {path}")

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index)
    return df.sort_index()


def build_price_metadata(px: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for ticker in px.columns:
        s = px[ticker].dropna()
        records.append(
            {
                "ticker": ticker,
                "valid_obs": int(s.shape[0]),
                "first_date": str(s.index.min().date()) if not s.empty else "",
                "last_date": str(s.index.max().date()) if not s.empty else "",
            }
        )

    meta = pd.DataFrame(records).sort_values(["valid_obs", "ticker"], ascending=[False, True])
    return meta


def prices_to_returns_pct(px: pd.DataFrame) -> pd.DataFrame:
    ret = px.pct_change() * 100.0
    return ret.dropna(how="all")


def align_stock_and_factors(
    ticker: str,
    px: pd.DataFrame,
    factors_pct: pd.DataFrame,
) -> pd.DataFrame:
    if ticker not in px.columns:
        return pd.DataFrame()

    stock_px = px[ticker].dropna()
    if stock_px.empty:
        return pd.DataFrame()

    stock_ret = stock_px.pct_change() * 100.0
    stock_ret = stock_ret.dropna()
    df = pd.concat(
        [
            stock_px.rename("px"),
            stock_ret.rename("ret_pct"),
            factors_pct[EXPECTED_FACTOR_COLUMNS],
        ],
        axis=1,
        join="inner",
    ).dropna()
    return df.sort_index()


def split_time_ordered(df: pd.DataFrame, train_frac: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(df)
    if n < 10:
        return pd.DataFrame(), pd.DataFrame()

    n_train = int(math.floor(n * train_frac))
    n_train = max(4, min(n_train, n - 1))
    train = df.iloc[:n_train].copy()
    test = df.iloc[n_train:].copy()
    return train, test


def _r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - (ss_res / ss_tot)


def _mse(y: np.ndarray, yhat: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    return float(np.mean((y - yhat) ** 2))


def _fit_ols_params(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    if sm is not None:
        res = sm.OLS(y, X).fit()
        return np.asarray(res.params, dtype=float)
    params, *_ = np.linalg.lstsq(X, y, rcond=None)
    return np.asarray(params, dtype=float)


def _fit_rlm_params(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    if sm is None:
        raise RuntimeError("statsmodels is required for RLM/Huber. Install statsmodels and retry.")
    res = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    return np.asarray(res.params, dtype=float)


def _method_id(method: str, rho: float) -> str:
    if method == "sketch_rlm":
        return f"{method}_rho_{rho:.3f}".replace(".", "p")
    return method


def _ticker_seed(seed: int, ticker: str) -> int:
    digest = hashlib.md5(ticker.encode("utf-8")).hexdigest()[:8]
    return seed + int(digest, 16)


def _sketch_indices(n_train: int, rho: float, seed: int, ticker: str) -> np.ndarray:
    m = max(4, int(math.floor(rho * n_train)))
    m = min(m, n_train)
    rng = np.random.default_rng(_ticker_seed(seed, ticker))
    idx = rng.choice(n_train, size=m, replace=False)
    return np.sort(idx)


def _fit_one_ticker(
    ticker: str,
    aligned: pd.DataFrame,
    method: str,
    rho: float,
    seed: int,
) -> ExperimentRow | None:
    train, test = split_time_ordered(aligned, train_frac=0.8)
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
        params = _fit_ols_params(X_train, y_train)
    elif method == "rlm":
        params = _fit_rlm_params(X_train, y_train)
    elif method == "sketch_rlm":
        idx = _sketch_indices(len(train), rho=rho, seed=seed, ticker=ticker)
        params = _fit_rlm_params(X_train[idx], y_train[idx])
    else:
        raise ValueError(f"Unknown method: {method}")
    fit_seconds = float(time.perf_counter() - start_t)

    yhat_train = X_train @ params
    yhat_test = X_test @ params

    return ExperimentRow(
        ticker=ticker,
        start=str(aligned.index.min().date()),
        end=str(aligned.index.max().date()),
        nobs_train=int(len(train)),
        nobs_test=int(len(test)),
        alpha=float(params[0]),
        beta_mkt=float(params[1]),
        beta_smb=float(params[2]),
        beta_hml=float(params[3]),
        train_r2=_r2_score(y_train, yhat_train),
        test_r2=_r2_score(y_test, yhat_test),
        train_mse=_mse(y_train, yhat_train),
        test_mse=_mse(y_test, yhat_test),
        fit_seconds=fit_seconds,
        method=method,
        rho=float(rho),
    )


def _append_row_to_csv(row: ExperimentRow, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row.__dict__])
    write_header = not path.exists()
    df.to_csv(path, mode="a", header=write_header, index=False)


def _append_failure_row(path: Path, ticker: str, reason: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{"ticker": ticker, "reason": reason}])
    write_header = not path.exists()
    df.to_csv(path, mode="a", header=write_header, index=False)


def compute_summary(
    results: pd.DataFrame,
    method: str,
    rho: float,
    ols_total_seconds: float | None = None,
    rlm_total_seconds: float | None = None,
) -> ExperimentSummary:
    if results.empty:
        return ExperimentSummary(
            method=method,
            rho=float(rho),
            mean_test_r2=float("nan"),
            median_test_r2=float("nan"),
            mean_test_mse=float("nan"),
            total_seconds=float("nan"),
            speedup_vs_ols=float("nan"),
            speedup_vs_rlm=float("nan"),
        )

    total_seconds = float(results["fit_seconds"].sum())
    speedup_vs_ols = float("nan")
    if ols_total_seconds is not None and total_seconds > 0:
        speedup_vs_ols = float(ols_total_seconds / total_seconds)

    speedup_vs_rlm = float("nan")
    if rlm_total_seconds is not None and total_seconds > 0:
        speedup_vs_rlm = float(rlm_total_seconds / total_seconds)

    return ExperimentSummary(
        method=method,
        rho=float(rho),
        mean_test_r2=float(results["test_r2"].mean()),
        median_test_r2=float(results["test_r2"].median()),
        mean_test_mse=float(results["test_mse"].mean()),
        total_seconds=total_seconds,
        speedup_vs_ols=speedup_vs_ols,
        speedup_vs_rlm=speedup_vs_rlm,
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
) -> tuple[pd.DataFrame, pd.DataFrame]:
    effective_rho = float(rho if method == "sketch_rlm" else 0.0)
    mid = _method_id(method, effective_rho)
    method_dir = out_dir / mid
    results_path = method_dir / "results.csv"
    failures_path = method_dir / "failures.csv"
    summary_path = method_dir / "summary.csv"

    if not resume:
        for p in [results_path, failures_path, summary_path]:
            if p.exists():
                p.unlink()

    done: set[str] = set()
    if resume and results_path.exists():
        prev = pd.read_csv(results_path)
        done = set(prev["ticker"].astype(str))

    loop_tickers = [canonicalize_ticker(t) for t in tickers if canonicalize_ticker(t) not in done]
    for i, ticker in enumerate(loop_tickers, start=1):
        aligned = align_stock_and_factors(ticker, prices, factors)
        if aligned.empty:
            _append_failure_row(failures_path, ticker, "no_aligned_data")
            continue
        try:
            row = _fit_one_ticker(
                ticker,
                aligned=aligned,
                method=method,
                rho=effective_rho,
                seed=seed,
            )
            if row is None:
                _append_failure_row(failures_path, ticker, "insufficient_samples")
                continue
            _append_row_to_csv(row, results_path)
        except Exception as e:
            _append_failure_row(failures_path, ticker, f"fit_error:{e}")

        if i % 25 == 0 or i == len(loop_tickers):
            print(f"[{mid}] progress {i}/{len(loop_tickers)}")

    if results_path.exists():
        results_df = pd.read_csv(results_path)
    else:
        results_df = pd.DataFrame(columns=list(ExperimentRow.__dataclass_fields__.keys()))

    summary_obj = compute_summary(results_df, method=method, rho=effective_rho)
    summary_df = pd.DataFrame([summary_obj.__dict__])
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)
    return results_df, summary_df


def _read_summary_by_method(experiment_out_dir: Path, method: str, rho: float) -> pd.DataFrame:
    mid = _method_id(method, rho)
    path = experiment_out_dir / mid / "summary.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def save_tradeoff_plot(summary_df: pd.DataFrame, out_path: Path) -> Path | None:
    if plt is None:
        return None
    if summary_df.empty:
        return None
    if "ols" not in set(summary_df["method"].astype(str)):
        return None

    baseline = summary_df[summary_df["method"] == "ols"].iloc[0]
    base_r2 = float(baseline["mean_test_r2"])
    base_mse = float(baseline["mean_test_mse"])

    work = summary_df.copy()
    work["delta_r2"] = base_r2 - work["mean_test_r2"].astype(float)
    work["delta_mse"] = work["mean_test_mse"].astype(float) - base_mse
    work["speedup"] = work["speedup_vs_ols"].astype(float)
    work = work.replace([np.inf, -np.inf], np.nan).dropna(subset=["speedup"])
    if work.empty:
        return None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(work["speedup"], work["delta_r2"], alpha=0.85)
    axes[1].scatter(work["speedup"], work["delta_mse"], alpha=0.85)
    for _, r in work.iterrows():
        label = f"{r['method']}({r['rho']})" if r["method"] == "sketch_rlm" else str(r["method"])
        axes[0].annotate(label, (r["speedup"], r["delta_r2"]))
        axes[1].annotate(label, (r["speedup"], r["delta_mse"]))

    axes[0].set_xlabel("Speedup vs OLS")
    axes[0].set_ylabel("Delta R2 (OLS - method)")
    axes[0].grid(alpha=0.25)
    axes[1].set_xlabel("Speedup vs OLS")
    axes[1].set_ylabel("Delta MSE (method - OLS)")
    axes[1].grid(alpha=0.25)
    fig.suptitle("FF3 Error-Speed Tradeoff")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def parse_rho_values(text: str) -> list[float]:
    vals = []
    for item in text.split(","):
        x = item.strip()
        if not x:
            continue
        vals.append(float(x))
    if not vals:
        raise ValueError("At least one rho is required.")
    return vals


def _build_universe(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    end = args.end.strip() or dt.date.today().isoformat()

    if args.candidate_csv:
        candidates = load_tickers_from_csv(Path(args.candidate_csv).resolve())
    else:
        candidates = fetch_sp1500_tickers()
    print(f"Candidate tickers: {len(candidates)}")

    px = download_prices(candidates, start=args.start, end=end, chunk_size=args.chunk_size)
    if px.empty:
        raise RuntimeError("No prices downloaded for candidate universe.")

    prices_path = _safe_write_parquet(px, out_dir / "raw_prices.parquet")
    meta = build_price_metadata(px)
    meta_path = out_dir / "raw_prices_metadata.csv"
    meta.to_csv(meta_path, index=False)

    selected = meta.head(args.top_n).copy()
    selected_path = out_dir / "selected_1000_tickers.csv"
    selected[["ticker", "valid_obs", "first_date", "last_date"]].to_csv(selected_path, index=False)

    print(f"Saved prices: {prices_path}")
    print(f"Saved metadata: {meta_path}")
    print(f"Saved selected tickers: {selected_path} (n={len(selected)})")
    return 0


def _ensure_prices_for_tickers(
    tickers: list[str],
    prices_path: Path,
    start: str,
    end: str,
    chunk_size: int,
) -> pd.DataFrame:
    if prices_path.exists() or prices_path.with_suffix(".csv").exists():
        px = load_prices_with_fallback(prices_path)
    else:
        px = pd.DataFrame()

    missing = [t for t in tickers if t not in px.columns]
    if missing:
        downloaded = download_prices(missing, start=start, end=end, chunk_size=chunk_size)
        px = pd.concat([px, downloaded], axis=1) if not px.empty else downloaded
        px = px.loc[:, ~px.columns.duplicated()].sort_index()
        _safe_write_parquet(px, prices_path)
    return px


def _load_tickers_for_run(args: argparse.Namespace) -> list[str]:
    tickers = load_tickers_from_csv(Path(args.tickers_file).resolve())
    if args.limit > 0:
        tickers = tickers[: args.limit]
    return tickers


def _run_experiment_cmd(args: argparse.Namespace) -> int:
    if args.method in {"rlm", "sketch_rlm"} and sm is None:
        raise RuntimeError("statsmodels is required for methods rlm/sketch_rlm. Install statsmodels and retry.")

    factors = load_ff3_factors(Path(args.factors).resolve())
    tickers = _load_tickers_for_run(args)
    if not tickers:
        raise ValueError("No tickers found in tickers file.")

    end = args.end.strip() or dt.date.today().isoformat()
    prices = _ensure_prices_for_tickers(
        tickers=tickers,
        prices_path=Path(args.prices_path).resolve(),
        start=args.start,
        end=end,
        chunk_size=args.chunk_size,
    )
    out_dir = Path(args.out_dir).resolve()
    _, summary = run_experiment(
        tickers=tickers,
        prices=prices,
        factors=factors,
        method=args.method,
        rho=float(args.rho),
        out_dir=out_dir,
        seed=int(args.seed),
        resume=bool(args.resume),
    )

    print("\nExperiment summary")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:,.6f}"))
    return 0


def _run_all_cmd(args: argparse.Namespace) -> int:
    if sm is None:
        raise RuntimeError("statsmodels is required for run-all (rlm/sketch_rlm). Install statsmodels and retry.")

    factors = load_ff3_factors(Path(args.factors).resolve())
    tickers = _load_tickers_for_run(args)
    if not tickers:
        raise ValueError("No tickers found in tickers file.")

    end = args.end.strip() or dt.date.today().isoformat()
    prices = _ensure_prices_for_tickers(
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
    )

    ols_total = float(ols_summary.iloc[0]["total_seconds"])
    rlm_total = float(rlm_summary.iloc[0]["total_seconds"])

    ols_result_path = out_dir / _method_id("ols", 0.0) / "results.csv"
    rlm_result_path = out_dir / _method_id("rlm", 0.0) / "results.csv"
    ols_results = pd.read_csv(ols_result_path) if ols_result_path.exists() else pd.DataFrame()
    rlm_results = pd.read_csv(rlm_result_path) if rlm_result_path.exists() else pd.DataFrame()

    summary_rows = [
        compute_summary(
            ols_results,
            method="ols",
            rho=0.0,
            ols_total_seconds=ols_total,
            rlm_total_seconds=rlm_total,
        ).__dict__,
        compute_summary(
            rlm_results,
            method="rlm",
            rho=0.0,
            ols_total_seconds=ols_total,
            rlm_total_seconds=rlm_total,
        ).__dict__,
    ]

    for rho in parse_rho_values(args.sketch_rhos):
        run_experiment(
            tickers=tickers,
            prices=prices,
            factors=factors,
            method="sketch_rlm",
            rho=float(rho),
            out_dir=out_dir,
            seed=int(args.seed),
            resume=bool(args.resume),
        )
        result_path = out_dir / _method_id("sketch_rlm", float(rho)) / "results.csv"
        results_df = pd.read_csv(result_path) if result_path.exists() else pd.DataFrame()
        summary_rows.append(
            compute_summary(
                results=results_df,
                method="sketch_rlm",
                rho=float(rho),
                ols_total_seconds=ols_total,
                rlm_total_seconds=rlm_total,
            ).__dict__
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = out_dir / "all_methods_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    tradeoff_path = out_dir / "tradeoff_speed_error.png"
    chart = save_tradeoff_plot(summary_df, tradeoff_path)

    print("\nAll methods summary")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:,.6f}"))
    print(f"\nSaved summary: {summary_path}")
    if chart is not None:
        print(f"Saved tradeoff plot: {chart}")
    else:
        print("Tradeoff plot was not created (matplotlib missing or insufficient data).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="FF3 1000-stock baseline + robust + sketching experiment pipeline."
    )
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build-universe", help="Build candidate universe and select top-N by history length.")
    b.add_argument("--candidate-csv", default="", help="Optional CSV path with ticker/symbol column.")
    b.add_argument("--top-n", type=int, default=1000, help="Number of selected stocks (default: 1000).")
    b.add_argument("--start", default="1900-01-01", help="Price download start date (YYYY-MM-DD).")
    b.add_argument("--end", default="", help="Price download end date (YYYY-MM-DD). Default: today.")
    b.add_argument("--chunk-size", type=int, default=100, help="yfinance batch size.")
    b.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "outputs" / "data"),
        help="Output directory for prices, metadata, and selected tickers.",
    )
    b.set_defaults(func=_build_universe)

    e = sub.add_parser("run-experiment", help="Run one method on selected tickers.")
    e.add_argument("--method", required=True, choices=["ols", "rlm", "sketch_rlm"])
    e.add_argument("--rho", type=float, default=0.2, help="Sketch ratio for sketch_rlm.")
    e.add_argument(
        "--factors",
        default=str(Path(__file__).resolve().parent / "data" / "french_fama.csv"),
        help="Path to FF3 factor CSV.",
    )
    e.add_argument(
        "--tickers-file",
        default=str(Path(__file__).resolve().parent / "outputs" / "data" / "selected_1000_tickers.csv"),
        help="Ticker list CSV.",
    )
    e.add_argument(
        "--prices-path",
        default=str(Path(__file__).resolve().parent / "outputs" / "data" / "raw_prices.parquet"),
        help="Cached price file path (.parquet preferred, .csv fallback supported).",
    )
    e.add_argument("--start", default="1900-01-01", help="Download start if cache missing.")
    e.add_argument("--end", default="", help="Download end if cache missing (default: today).")
    e.add_argument("--chunk-size", type=int, default=100, help="yfinance batch size for missing tickers.")
    e.add_argument("--seed", type=int, default=42, help="Random seed.")
    e.set_defaults(resume=True)
    e.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Disable resume and re-run all tickers for the target method.",
    )
    e.add_argument("--limit", type=int, default=0, help="Run only first N tickers (0 means all).")
    e.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "outputs" / "experiments"),
        help="Experiment output directory.",
    )
    e.set_defaults(func=_run_experiment_cmd)

    a = sub.add_parser("run-all", help="Run OLS, RLM and sketch_rho groups, then aggregate.")
    a.add_argument(
        "--factors",
        default=str(Path(__file__).resolve().parent / "data" / "french_fama.csv"),
        help="Path to FF3 factor CSV.",
    )
    a.add_argument(
        "--tickers-file",
        default=str(Path(__file__).resolve().parent / "outputs" / "data" / "selected_1000_tickers.csv"),
        help="Ticker list CSV.",
    )
    a.add_argument(
        "--prices-path",
        default=str(Path(__file__).resolve().parent / "outputs" / "data" / "raw_prices.parquet"),
        help="Cached price file path.",
    )
    a.add_argument("--start", default="1900-01-01", help="Download start if cache missing.")
    a.add_argument("--end", default="", help="Download end if cache missing (default: today).")
    a.add_argument("--chunk-size", type=int, default=100, help="yfinance batch size for missing tickers.")
    a.add_argument("--seed", type=int, default=42, help="Random seed.")
    a.set_defaults(resume=True)
    a.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Disable resume and re-run all methods from scratch.",
    )
    a.add_argument("--limit", type=int, default=0, help="Run only first N tickers (0 means all).")
    a.add_argument("--sketch-rhos", default="0.1,0.2,0.3,0.5", help="Comma-separated sketch ratios.")
    a.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "outputs" / "experiments"),
        help="Experiment output directory.",
    )
    a.set_defaults(func=_run_all_cmd)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
