from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def _load_and_merge(uniform_path: Path, sketch2_path: Path, sketch3_path: Path) -> pd.DataFrame:
    uniform = pd.read_csv(uniform_path)
    sketch2 = pd.read_csv(sketch2_path)
    sketch3 = pd.read_csv(sketch3_path)

    base_rows = sketch3[sketch3["method"].isin(["ols", "rlm"])].copy()
    if base_rows.empty:
        base_rows = sketch2[sketch2["method"].isin(["ols", "rlm"])].copy()
    if base_rows.empty:
        base_rows = uniform[uniform["method"].isin(["ols", "rlm"])].copy()

    uniform_rows = uniform[uniform["method"] == "sketch_rlm"].copy()
    sketch2_rows = sketch2[sketch2["method"] == "sketch2_rlm"].copy()
    sketch3_rows = sketch3[sketch3["method"] == "sketch3_rlm"].copy()
    merged = pd.concat([base_rows, uniform_rows, sketch2_rows, sketch3_rows], ignore_index=True)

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
    merged["rho"] = merged["rho"].astype(float).round(3)
    merged["order"] = merged.apply(lambda r: order_map[(str(r["method"]), float(r["rho"]))], axis=1)
    merged = merged.sort_values("order").reset_index(drop=True)
    return merged


def _display_label(method: str, rho: float) -> str:
    if method == "ols":
        return "OLS"
    if method == "rlm":
        return "RLM"
    if method == "sketch_rlm":
        return f"Uniform\n$\\rho$={rho:.1f}"
    if method == "sketch2_rlm":
        return f"Sketch 2\n$\\rho$={rho:.1f}"
    if method == "sketch3_rlm":
        return f"Sketch 3\n$\\rho$={rho:.1f}"
    return f"{method}\n$\\rho$={rho:.1f}"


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


def _family_name(method: str) -> str:
    if method == "ols":
        return "OLS"
    if method == "rlm":
        return "RLM"
    if method == "sketch_rlm":
        return "Uniform"
    if method == "sketch2_rlm":
        return "Sketch 2"
    if method == "sketch3_rlm":
        return "Sketch 3"
    return method


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.dpi": 180,
            "savefig.dpi": 300,
        }
    )


def save_paper_figure(summary_df: pd.DataFrame, out_base: Path) -> list[Path]:
    _configure_style()

    x = np.arange(len(summary_df))
    labels = [_display_label(str(r["method"]), float(r["rho"])) for _, r in summary_df.iterrows()]
    colors = [_bar_color(str(r["method"]), float(r["rho"])) for _, r in summary_df.iterrows()]

    rlm_row = summary_df[summary_df["method"] == "rlm"].iloc[0]
    ols_row = summary_df[summary_df["method"] == "ols"].iloc[0]
    rlm_r2 = float(rlm_row["mean_test_r2"])
    rlm_mse = float(rlm_row["mean_test_mse"])
    ols_r2 = float(ols_row["mean_test_r2"])
    ols_mse = float(ols_row["mean_test_mse"])

    fig = plt.figure(figsize=(20, 7.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.2], wspace=0.28)
    ax_r2 = fig.add_subplot(gs[0, 0])
    ax_mse = fig.add_subplot(gs[0, 1])
    ax_rt = fig.add_subplot(gs[0, 2])

    family_breaks = [1.5, 5.5, 9.5]

    bars_r2 = ax_r2.bar(x, summary_df["mean_test_r2"].astype(float), color=colors, edgecolor="#333333", linewidth=0.4)
    ax_r2.axhline(rlm_r2, color="#4A4A4A", linestyle="--", linewidth=1.1, label="RLM reference")
    ax_r2.axhline(ols_r2, color="#7F7F7F", linestyle=":", linewidth=1.0, label="OLS reference")
    r2_vals = summary_df["mean_test_r2"].astype(float)
    ax_r2.set_ylim(float(r2_vals.min()) - 0.0025, float(r2_vals.max()) + 0.0018)
    ax_r2.set_ylabel("Mean Test $R^2$")
    ax_r2.set_title("(a) Predictive Fit")
    ax_r2.set_xticks(x)
    ax_r2.set_xticklabels(labels)
    ax_r2.grid(axis="y", alpha=0.22)
    for xpos in family_breaks:
        ax_r2.axvline(xpos, color="#D9D9D9", linewidth=1.0)
    for i, v in enumerate(r2_vals):
        ax_r2.text(i, v + 0.00012, f"{v:.4f}", ha="center", va="bottom", fontsize=8)

    bars_mse = ax_mse.bar(x, summary_df["mean_test_mse"].astype(float), color=colors, edgecolor="#333333", linewidth=0.4)
    ax_mse.axhline(rlm_mse, color="#4A4A4A", linestyle="--", linewidth=1.1)
    ax_mse.axhline(ols_mse, color="#7F7F7F", linestyle=":", linewidth=1.0)
    mse_vals = summary_df["mean_test_mse"].astype(float)
    ax_mse.set_ylim(float(mse_vals.min()) - 0.0100, float(mse_vals.max()) + 0.0100)
    ax_mse.set_ylabel("Mean Test MSE")
    ax_mse.set_title("(b) Prediction Error")
    ax_mse.set_xticks(x)
    ax_mse.set_xticklabels(labels)
    ax_mse.grid(axis="y", alpha=0.22)
    for xpos in family_breaks:
        ax_mse.axvline(xpos, color="#D9D9D9", linewidth=1.0)
    for i, v in enumerate(mse_vals):
        ax_mse.text(i, v + 0.00045, f"{v:.4f}", ha="center", va="bottom", fontsize=8)

    runtime_vals = summary_df["total_seconds"].astype(float)
    bars_rt = ax_rt.bar(x, runtime_vals, color=colors, edgecolor="#333333", linewidth=0.4)
    ax_rt.set_yscale("log")
    ax_rt.set_ylabel("Total Runtime (seconds, log scale)")
    ax_rt.set_title("(c) Computational Cost")
    ax_rt.set_xticks(x)
    ax_rt.set_xticklabels(labels)
    ax_rt.grid(axis="y", alpha=0.22, which="both")
    for xpos in family_breaks:
        ax_rt.axvline(xpos, color="#D9D9D9", linewidth=1.0)
    for i, (method, v, bar) in enumerate(zip(summary_df["method"], runtime_vals, bars_rt)):
        speedup = float(summary_df.iloc[i]["speedup_vs_rlm"])
        y = float(bar.get_height())
        ax_rt.text(i, y * 1.08, f"{v:.2f}s", ha="center", va="bottom", fontsize=8)
        if method not in {"ols", "rlm"}:
            ax_rt.text(i, y / 1.28, f"{speedup:.2f}x\nvs RLM", ha="center", va="top", fontsize=7, color="#2F2F2F")

    family_centers = {
        "Baselines": 0.5,
        "Uniform": 3.5,
        "Sketch 2": 7.5,
        "Sketch 3": 11.5,
    }
    for ax in [ax_r2, ax_mse, ax_rt]:
        transform = ax.get_xaxis_transform()
        for text, center in family_centers.items():
            ax.text(
                center,
                -0.18,
                text,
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
        Patch(facecolor="#F28E2B", edgecolor="#333333", label="Uniform row sampling"),
        Patch(facecolor="#4CAF50", edgecolor="#333333", label="Sketch 2"),
        Patch(facecolor="#3D85C6", edgecolor="#333333", label="Sketch 3"),
    ]
    fig.legend(
        legend_handles,
        [h.get_label() for h in legend_handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=5,
        frameon=False,
    )
    fig.suptitle(
        "FF3 Sketching Comparison: Uniform Sampling vs. Sketch 2 vs. Sketch 3",
        y=1.08,
        fontsize=14,
    )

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
        description="Create a publication-style comparison figure for OLS, RLM, uniform sketching, Sketch 2, and Sketch 3."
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
        "--out-base",
        default=str(Path(__file__).resolve().parent / "outputs" / "paper_figures" / "ff3_sketch_compare_all"),
        help="Output path without extension. Both .png and .pdf will be written.",
    )
    args = parser.parse_args()

    summary_df = _load_and_merge(
        Path(args.uniform_summary).resolve(),
        Path(args.sketch2_summary).resolve(),
        Path(args.sketch3_summary).resolve(),
    )
    saved = save_paper_figure(summary_df, Path(args.out_base).resolve())
    print("Saved figure files:")
    for path in saved:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
