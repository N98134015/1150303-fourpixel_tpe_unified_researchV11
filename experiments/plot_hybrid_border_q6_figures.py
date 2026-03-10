"""Plot Q6 border/fallback evidence figures from hybrid-border validation outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(x) -> np.ndarray | float:
    arr = np.asarray(x, dtype=float)
    out = 100.0 * arr
    if out.ndim == 0:
        return float(out)
    return out


def plot_nonzero_by_n(n_df: pd.DataFrame, out_path: Path, dpi: int) -> None:
    n_df = n_df.sort_values("n_pixels").reset_index(drop=True)
    x = np.arange(len(n_df))

    fig, ax1 = plt.subplots(figsize=(11.5, 5), dpi=dpi)
    ax2 = ax1.twinx()

    ax1.bar(
        x,
        n_df["total_blocks"].to_numpy(dtype=float),
        color="#60a5fa",
        alpha=0.6,
        label="Total blocks",
    )
    ax2.plot(
        x,
        _pct(n_df["nonzero_ratio"].to_numpy(dtype=float)),
        color="#ef4444",
        marker="o",
        linewidth=1.8,
        label="Nonzero sum-diff ratio (%)",
    )

    labels = [str(int(v)) for v in n_df["n_pixels"].to_numpy()]
    ax1.set_xticks(x, labels, rotation=0)
    ax1.set_xlabel("n (pixels in block)")
    ax1.set_ylabel("Block count")
    ax2.set_ylabel("Nonzero sum-diff ratio (%)")
    ax1.set_title("Q6 Evidence A: Nonzero block-sum differences by n")
    ax1.grid(axis="y", alpha=0.25)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_fallback_vs_nonfallback(fb_df: pd.DataFrame, out_path: Path, dpi: int) -> None:
    order = ["fallback", "nonfallback"]
    df = fb_df.copy()
    df["bucket"] = pd.Categorical(df["bucket"], categories=order, ordered=True)
    df = df.sort_values("bucket").reset_index(drop=True)

    x = np.arange(len(df))
    y = _pct(df["nonzero_ratio"].to_numpy(dtype=float))

    fig, ax = plt.subplots(figsize=(8, 5), dpi=dpi)
    bars = ax.bar(x, y, color=["#f59e0b", "#22c55e"], width=0.55)
    ax.set_xticks(x, df["bucket"].astype(str).to_list())
    ax.set_ylabel("Nonzero sum-diff ratio (%)")
    ax.set_title("Q6 Evidence B: Fallback vs Nonfallback")
    ax.grid(axis="y", alpha=0.25)

    for i, b in enumerate(bars):
        t = int(df.loc[i, "total_blocks"])
        nz = int(df.loc[i, "nonzero_blocks"])
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(0.01, 0.02 * max(y.max(), 1.0)),
            f"{y[i]:.4f}%\n({nz}/{t})",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_nonzero_distribution(block_df: pd.DataFrame, out_path: Path, dpi: int) -> None:
    nz = block_df[block_df["nonzero_diff"] == 1].copy()
    if nz.empty:
        fig, ax = plt.subplots(figsize=(9, 4), dpi=dpi)
        ax.text(0.5, 0.5, "No nonzero-diff blocks found.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
        return

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), dpi=dpi)

    axs[0].hist(nz["abs_sum_diff"].to_numpy(dtype=float), bins=20, color="#8b5cf6", alpha=0.8)
    axs[0].set_xlabel("|cipher_sum - plain_sum|")
    axs[0].set_ylabel("Block count")
    axs[0].set_title("Absolute sum-diff distribution (nonzero blocks)")
    axs[0].grid(axis="y", alpha=0.25)

    colors = np.where(nz["fallback_triggered"].to_numpy(dtype=int) == 1, "#f59e0b", "#22c55e")
    axs[1].scatter(
        nz["n_pixels"].to_numpy(dtype=float),
        nz["sum_diff"].to_numpy(dtype=float),
        c=colors,
        alpha=0.85,
        s=26,
    )
    axs[1].axhline(0, color="#6b7280", linestyle="--", linewidth=1.0)
    axs[1].set_xlabel("n (pixels in block)")
    axs[1].set_ylabel("sum_diff = cipher_sum - plain_sum")
    axs[1].set_title("Nonzero blocks: n vs sum_diff")
    axs[1].grid(alpha=0.25)
    axs[1].legend(
        handles=[
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#f59e0b", markersize=7, label="fallback"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#22c55e", markersize=7, label="nonfallback"),
        ],
        loc="best",
    )

    fig.suptitle("Q6 Evidence C: Nonzero block details", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--report-json",
        type=Path,
        default=Path("out/validate_hybrid_border/hybrid_border_roundtrip_report.json"),
    )
    ap.add_argument(
        "--n-summary-csv",
        type=Path,
        default=Path("out/validate_hybrid_border/hybrid_border_n_summary.csv"),
    )
    ap.add_argument(
        "--fallback-summary-csv",
        type=Path,
        default=Path("out/validate_hybrid_border/hybrid_border_fallback_summary.csv"),
    )
    ap.add_argument(
        "--block-details-csv",
        type=Path,
        default=Path("out/validate_hybrid_border/hybrid_border_block_details.csv"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("out/validate_hybrid_border/fig_q6"),
    )
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    report = _read_json(args.report_json)
    n_df = pd.read_csv(args.n_summary_csv)
    fb_df = pd.read_csv(args.fallback_summary_csv)
    block_df = pd.read_csv(args.block_details_csv) if args.block_details_csv.exists() else pd.DataFrame()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    p1 = args.out_dir / "q6_nonzero_ratio_by_n.png"
    p2 = args.out_dir / "q6_fallback_vs_nonfallback.png"
    p3 = args.out_dir / "q6_nonzero_distribution.png"

    plot_nonzero_by_n(n_df, p1, args.dpi)
    plot_fallback_vs_nonfallback(fb_df, p2, args.dpi)
    plot_nonzero_distribution(block_df, p3, args.dpi)

    quick = {
        "roundtrip_exact_rate": report.get("roundtrip_exact_rate"),
        "nonzero_block_ratio": report.get("nonzero_block_ratio"),
        "all_nonzero_blocks_are_fallback": report.get("all_nonzero_blocks_are_fallback"),
        "n_values_with_nonzero": report.get("n_values_with_nonzero", []),
    }
    (args.out_dir / "q6_quick_summary.json").write_text(
        json.dumps(quick, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"[saved] {p1}")
    print(f"[saved] {p2}")
    print(f"[saved] {p3}")
    print(f"[saved] {args.out_dir / 'q6_quick_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
