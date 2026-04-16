from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.dpi": 180,
            "savefig.dpi": 300,
        }
    )


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["method"] = df["method"].astype(str)
    df["rho"] = df["rho"].astype(float).round(3)
    return df


def _short_label(method: str, rho: float) -> str:
    if method == "ols":
        return "OLS"
    if method == "rlm":
        return "RLM"
    return f"{rho:.1f}"


def _family_name(method: str) -> str:
    if method == "ols" or method == "rlm":
        return "Baselines"
    if method == "sketch_rlm":
        return "Uniform"
    if method == "sketch2_rlm":
        return "Sketch 2"
    if method == "sketch3_rlm":
        return "Sketch 3"
    return method


def _bar_color(method: str, rho: float) -> str:
    if method == "ols":
        return "#4C78A8"
    if method == "rlm":
        return "#5F6B6D"
    if method == "sketch_rlm":
        palette = {0.1: "#F6BD60", 0.2: "#F4A259", 0.3: "#F28E2B", 0.5: "#D97706"}
        return palette[round(float(rho), 1)]
    if method == "sketch2_rlm":
        palette = {0.1: "#B7D77A", 0.2: "#7BC96F", 0.3: "#4CAF50", 0.5: "#2E7D32"}
        return palette[round(float(rho), 1)]
    if method == "sketch3_rlm":
        palette = {0.1: "#9CC5E7", 0.2: "#6FA8DC", 0.3: "#3D85C6", 0.5: "#1C4587"}
        return palette[round(float(rho), 1)]
    return "#999999"


def _order_for(method: str, rho: float) -> int:
    order_map: dict[tuple[str, float], int] = {
        ("ols", 0.0): 0,
        ("rlm", 0.0): 1,
        ("sketch_rlm", 0.1): 2,
        ("sketch_rlm", 0.2): 3,
        ("sketch_rlm", 0.3): 4,
        ("sketch_rlm", 0.5): 5,
        ("sketch2_rlm", 0.1): 6,
        ("sketch2_rlm", 0.2): 7,
        ("sketch2_rlm", 0.3): 8,
        ("sketch2_rlm", 0.5): 9,
        ("sketch3_rlm", 0.1): 10,
        ("sketch3_rlm", 0.2): 11,
        ("sketch3_rlm", 0.3): 12,
        ("sketch3_rlm", 0.5): 13,
    }
    return order_map[(method, round(float(rho), 1))]


def _build_progression_frames(
    uniform_df: pd.DataFrame,
    sketch2_df: pd.DataFrame,
    sketch3_df: pd.DataFrame,
) -> list[tuple[str, pd.DataFrame]]:
    fig1 = pd.concat(
        [
            uniform_df[uniform_df["method"].isin(["ols", "rlm"])],
            uniform_df[uniform_df["method"] == "sketch_rlm"],
        ],
        ignore_index=True,
    )
    fig2 = pd.concat(
        [
            sketch2_df[sketch2_df["method"].isin(["ols", "rlm"])],
            uniform_df[uniform_df["method"] == "sketch_rlm"],
            sketch2_df[sketch2_df["method"] == "sketch2_rlm"],
        ],
        ignore_index=True,
    )
    fig3 = pd.concat(
        [
            sketch3_df[sketch3_df["method"].isin(["ols", "rlm"])],
            uniform_df[uniform_df["method"] == "sketch_rlm"],
            sketch2_df[sketch2_df["method"] == "sketch2_rlm"],
            sketch3_df[sketch3_df["method"] == "sketch3_rlm"],
        ],
        ignore_index=True,
    )

    frames = [
        ("01_baseline_random", fig1),
        ("02_add_sketch2", fig2),
        ("03_all_methods", fig3),
    ]
    out: list[tuple[str, pd.DataFrame]] = []
    for name, df in frames:
        work = df.copy()
        work["order"] = work.apply(lambda r: _order_for(str(r["method"]), float(r["rho"])), axis=1)
        work = work.sort_values("order").reset_index(drop=True)
        out.append((name, work))
    return out


def _group_boundaries(df: pd.DataFrame) -> tuple[list[float], dict[str, float]]:
    families = [_family_name(m) for m in df["method"].tolist()]
    boundaries: list[float] = []
    centers: dict[str, float] = {}
    start = 0
    current = families[0]
    for idx, fam in enumerate(families[1:], start=1):
        if fam != current:
            boundaries.append(idx - 0.5)
            centers[current] = (start + idx - 1) / 2.0
            start = idx
            current = fam
    centers[current] = (start + len(families) - 1) / 2.0
    return boundaries, centers


def save_progression_figure(summary_df: pd.DataFrame, title: str, out_base: Path) -> list[Path]:
    _configure_style()
    x = np.arange(len(summary_df))
    labels = [_short_label(str(r["method"]), float(r["rho"])) for _, r in summary_df.iterrows()]
    colors = [_bar_color(str(r["method"]), float(r["rho"])) for _, r in summary_df.iterrows()]

    rlm_row = summary_df[summary_df["method"] == "rlm"].iloc[0]
    ols_row = summary_df[summary_df["method"] == "ols"].iloc[0]
    rlm_r2 = float(rlm_row["mean_test_r2"])
    rlm_mse = float(rlm_row["mean_test_mse"])
    ols_r2 = float(ols_row["mean_test_r2"])
    ols_mse = float(ols_row["mean_test_mse"])
    family_breaks, family_centers = _group_boundaries(summary_df)

    fig = plt.figure(figsize=(24, 8.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.08, 1.24], wspace=0.26)
    ax_r2 = fig.add_subplot(gs[0, 0])
    ax_mse = fig.add_subplot(gs[0, 1])
    ax_rt = fig.add_subplot(gs[0, 2])

    r2_vals = summary_df["mean_test_r2"].astype(float)
    ax_r2.bar(x, r2_vals, color=colors, edgecolor="#333333", linewidth=0.5)
    ax_r2.axhline(rlm_r2, color="#4A4A4A", linestyle="--", linewidth=1.2, label="RLM ref.")
    ax_r2.axhline(ols_r2, color="#7F7F7F", linestyle=":", linewidth=1.1, label="OLS ref.")
    ax_r2.set_ylim(float(r2_vals.min()) - 0.0035, float(r2_vals.max()) + 0.0022)
    ax_r2.set_ylabel("Mean Test $R^2$")
    ax_r2.set_title("(a) Predictive Fit")
    ax_r2.set_xticks(x)
    ax_r2.set_xticklabels(labels, rotation=0)
    ax_r2.grid(axis="y", alpha=0.22)
    for xpos in family_breaks:
        ax_r2.axvline(xpos, color="#DADADA", linewidth=1.0)
    for i, v in enumerate(r2_vals):
        ax_r2.text(i, v + 0.00018, f"{v:.4f}", ha="center", va="bottom", fontsize=8)

    mse_vals = summary_df["mean_test_mse"].astype(float)
    ax_mse.bar(x, mse_vals, color=colors, edgecolor="#333333", linewidth=0.5)
    ax_mse.axhline(rlm_mse, color="#4A4A4A", linestyle="--", linewidth=1.2)
    ax_mse.axhline(ols_mse, color="#7F7F7F", linestyle=":", linewidth=1.1)
    ax_mse.set_ylim(float(mse_vals.min()) - 0.012, float(mse_vals.max()) + 0.012)
    ax_mse.set_ylabel("Mean Test MSE")
    ax_mse.set_title("(b) Prediction Error")
    ax_mse.set_xticks(x)
    ax_mse.set_xticklabels(labels, rotation=0)
    ax_mse.grid(axis="y", alpha=0.22)
    for xpos in family_breaks:
        ax_mse.axvline(xpos, color="#DADADA", linewidth=1.0)
    for i, v in enumerate(mse_vals):
        ax_mse.text(i, v + 0.00055, f"{v:.4f}", ha="center", va="bottom", fontsize=8)

    runtime_vals = summary_df["total_seconds"].astype(float)
    bars_rt = ax_rt.bar(x, runtime_vals, color=colors, edgecolor="#333333", linewidth=0.5)
    ax_rt.set_yscale("log")
    ax_rt.set_ylabel("Total Runtime (seconds, log scale)")
    ax_rt.set_title("(c) Computational Cost")
    ax_rt.set_xticks(x)
    ax_rt.set_xticklabels(labels, rotation=0)
    ax_rt.grid(axis="y", alpha=0.22, which="both")
    for xpos in family_breaks:
        ax_rt.axvline(xpos, color="#DADADA", linewidth=1.0)
    for i, (method, runtime, bar) in enumerate(zip(summary_df["method"], runtime_vals, bars_rt)):
        y = float(bar.get_height())
        ax_rt.text(i, y * 1.1, f"{runtime:.2f}s", ha="center", va="bottom", fontsize=8)
        if method not in {"ols", "rlm"}:
            speedup = float(summary_df.iloc[i]["speedup_vs_rlm"])
            ax_rt.text(i, y / 1.33, f"{speedup:.2f}x\nvs RLM", ha="center", va="top", fontsize=7, color="#2F2F2F")

    for ax in [ax_r2, ax_mse, ax_rt]:
        transform = ax.get_xaxis_transform()
        for fam, center in family_centers.items():
            ax.text(
                center,
                -0.16,
                fam,
                transform=transform,
                ha="center",
                va="top",
                fontsize=10,
                fontweight="bold",
                clip_on=False,
            )

    legend_handles = [
        Patch(facecolor="#4C78A8", edgecolor="#333333", label="OLS"),
        Patch(facecolor="#5F6B6D", edgecolor="#333333", label="RLM (Huber)"),
    ]
    present_methods = set(summary_df["method"].tolist())
    if "sketch_rlm" in present_methods:
        legend_handles.append(Patch(facecolor="#F28E2B", edgecolor="#333333", label="Uniform"))
    if "sketch2_rlm" in present_methods:
        legend_handles.append(Patch(facecolor="#4CAF50", edgecolor="#333333", label="Sketch 2"))
    if "sketch3_rlm" in present_methods:
        legend_handles.append(Patch(facecolor="#3D85C6", edgecolor="#333333", label="Sketch 3"))

    fig.legend(
        legend_handles,
        [h.get_label() for h in legend_handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(legend_handles),
        frameon=False,
    )
    fig.suptitle(title, y=1.06, fontsize=15)

    out_base.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for suffix in [".png", ".pdf"]:
        path = out_base.with_suffix(suffix)
        fig.savefig(path, bbox_inches="tight")
        saved.append(path)
    plt.close(fig)
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create three progression figures: baseline+uniform, +Sketch 2, and +Sketch 3."
    )
    parser.add_argument(
        "--uniform-summary",
        default=str(Path(__file__).resolve().parent / "outputs" / "experiments" / "all_methods_summary.csv"),
        help="Summary CSV for the uniform row-sampling sketch baseline.",
    )
    parser.add_argument(
        "--sketch2-summary",
        default=str(Path(__file__).resolve().parent / "outputs" / "experiments_sketch2" / "all_methods_summary.csv"),
        help="Summary CSV for the Sketch 2 results.",
    )
    parser.add_argument(
        "--sketch3-summary",
        default=str(Path(__file__).resolve().parent / "outputs" / "experiments_sketch3" / "all_methods_summary.csv"),
        help="Summary CSV for the Sketch 3 results.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "outputs" / "paper_figures" / "progression"),
        help="Output directory for the three progression figures.",
    )
    args = parser.parse_args()

    uniform_df = _read_csv(Path(args.uniform_summary).resolve())
    sketch2_df = _read_csv(Path(args.sketch2_summary).resolve())
    sketch3_df = _read_csv(Path(args.sketch3_summary).resolve())
    frames = _build_progression_frames(uniform_df, sketch2_df, sketch3_df)

    titles = {
        "01_baseline_random": "FF3 Comparison I: Baselines and Uniform Sampling",
        "02_add_sketch2": "FF3 Comparison II: Adding Sketch 2",
        "03_all_methods": "FF3 Comparison III: Adding Sketch 3",
    }

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_all: list[Path] = []
    for name, frame in frames:
        out_base = out_dir / f"ff3_{name}"
        saved = save_progression_figure(frame, titles[name], out_base)
        saved_all.extend(saved)

    print("Saved progression figure files:")
    for path in saved_all:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
