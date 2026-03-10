#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""experiments/_legacy/plot_robustness_curves.py

Robustness curve plotting utility (paper-style).

事實依據（為何需要改版）
------------------------
舊版腳本會以 group_cols = ["disturb","spe_mode","key_kind","perm_kind","block_size"] 分組，
因此「每個方法」會各自輸出一張圖，導致每張圖只有 **單條線**。
這個行為在您提供的截圖中已經出現：robust_ssim_crop_* 會變成「一個方法一張圖」，
而不是「同一張圖上比較 12 個方法」。

本改版腳本的目標
----------------
1) 以同一張圖同時比較 12 條曲線（3px/4px × key_kind(2) × perm_kind(3)）。
2) 依照 disturb × metric × block_size 產出「32 張圖」：
   - crop/gaussian/jpeg/saltpepper × psnr/ssim × block_size(8/16/32/64)

輸入
----
- <in-dir>/robustness_mean.csv
  此檔案由 experiments/run_comprehensive_experiment.py 產生。
  其欄位至少包含：
    disturb, param, block_size, spe_mode, key_kind, perm_kind, psnr, ssim

使用方式
--------
python experiments/_legacy/plot_robustness_curves.py \
  --in-dir out/grid_run \
  --out-dir out/grid_run/fig_robust

如果您的 robustness_mean.csv 同時包含多個 key_mode / perm_seed_mode / channel_mode，
為避免把不同設定混在同一張圖，本腳本會要求您用參數指定要保留哪一種：
  --key-mode continuous --perm-seed-mode continuous --channel-mode shared

輸出
----
- curve_{disturb}_{metric}_block_size={B}.png
  例如：curve_crop_ssim_block_size=32.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Optional

import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt


# -----------------------------
# Plot styling (shared mapping)
# -----------------------------
_PALETTE_12 = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
    "#999999",  # gray
    "#8C564B",  # brown
    "#332288",  # indigo
    "#44AA99",  # teal
]
_MARKERS_12 = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "+"]

_STYLE_MAP: Dict[str, Dict[str, str]] = {}


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _ensure_style_for_labels(labels: Sequence[str]) -> None:
    """Assign deterministic style for any unseen label."""
    for lab in sorted(set(labels)):
        if lab in _STYLE_MAP:
            continue
        idx = len(_STYLE_MAP)
        _STYLE_MAP[lab] = {
            "color": _PALETTE_12[idx % len(_PALETTE_12)],
            "marker": _MARKERS_12[idx % len(_MARKERS_12)],
            "linestyle": "-",  # keep solid; marker already distinguishes well
        }


def _require_single_value_or_filter(df: pd.DataFrame, col: str, selected: Optional[str]) -> pd.DataFrame:
    """避免把不同實驗設定混在同一張圖。

    - 若 selected 有提供：直接 filter。
    - 若 selected 未提供：
        - 若 df[col] 只有一種值：允許通過。
        - 若 df[col] 有多種值：直接中止並要求使用者指定。
    """
    if col not in df.columns:
        return df

    if selected is not None:
        df2 = df[df[col].astype(str) == str(selected)].copy()
        if df2.empty:
            raise SystemExit(f"Filter {col}={selected} produced empty dataframe. Available: {sorted(df[col].astype(str).unique())}")
        return df2

    uniq = sorted(df[col].astype(str).unique())
    if len(uniq) > 1:
        raise SystemExit(
            f"robustness_mean.csv contains multiple '{col}' values: {uniq}. "
            f"Please specify --{col.replace('_','-')} <value> to avoid mixing settings."
        )
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="grid output dir containing robustness_mean.csv")
    ap.add_argument("--out-dir", required=True)

    # Backward compatible flag: old script had --metric.
    # New script supports multiple metrics in one run.
    ap.add_argument("--metric", choices=["psnr", "ssim"], default=None, help="(deprecated) plot only one metric")
    ap.add_argument("--metrics", nargs="+", choices=["psnr", "ssim"], default=None, help="plot one or both metrics (default: psnr ssim)")

    ap.add_argument("--disturbs", nargs="+", default=None, help="subset of disturbs to plot (default: all in CSV)")
    ap.add_argument("--block-sizes", nargs="+", type=int, default=None, help="subset of block sizes to plot (default: all in CSV)")

    # Disambiguation filters (important for rigor)
    ap.add_argument("--key-mode", default=None)
    ap.add_argument("--perm-seed-mode", default=None)
    ap.add_argument("--channel-mode", default=None)

    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)

    csv_path = in_dir / "robustness_mean.csv"
    if not csv_path.exists():
        raise SystemExit(f"Missing: {csv_path}. Please run run_comprehensive_experiment.py first.")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise SystemExit(f"Empty CSV: {csv_path}")

    required = ["disturb", "param", "block_size", "spe_mode", "key_kind", "perm_kind", "psnr", "ssim"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"robustness_mean.csv missing required columns: {missing}. Columns={list(df.columns)}")

    # Avoid mixing multiple experimental modes unless user explicitly filters.
    df = _require_single_value_or_filter(df, "key_mode", args.key_mode)
    df = _require_single_value_or_filter(df, "perm_seed_mode", args.perm_seed_mode)
    df = _require_single_value_or_filter(df, "channel_mode", args.channel_mode)

    # Determine which metrics to plot.
    if args.metrics is not None:
        metrics = list(args.metrics)
    elif args.metric is not None:
        metrics = [args.metric]
    else:
        metrics = ["psnr", "ssim"]

    # Determine disturbs and block sizes.
    disturbs = list(args.disturbs) if args.disturbs is not None else sorted(df["disturb"].astype(str).unique())
    block_sizes = list(args.block_sizes) if args.block_sizes is not None else sorted(df["block_size"].astype(int).unique())

    # Build method label (12 lines expected in your experimental design)
    df = df.copy()
    df["method"] = df["spe_mode"].astype(str) + "/" + df["key_kind"].astype(str) + "/" + df["perm_kind"].astype(str)

    methods = sorted(df["method"].unique())
    _ensure_style_for_labels(methods)

    if args.verbose:
        print(f"[info] methods ({len(methods)}): {methods}")
        print(f"[info] disturbs: {disturbs}")
        print(f"[info] block_sizes: {block_sizes}")
        print(f"[info] metrics: {metrics}")

    # Axis label for param depending on disturb type (based on run_comprehensive_experiment.py conventions)
    param_xlabel = {
        "crop": "crop fraction",
        "gaussian": "sigma",
        "jpeg": "JPEG quality",
        "saltpepper": "salt&pepper prob",
    }

    n_written = 0

    for disturb in disturbs:
        df_d = df[df["disturb"].astype(str) == str(disturb)]
        if df_d.empty:
            if args.verbose:
                print(f"[skip] disturb={disturb}: no rows")
            continue

        for metric in metrics:
            for b in block_sizes:
                df_b = df_d[df_d["block_size"].astype(int) == int(b)]
                if df_b.empty:
                    if args.verbose:
                        print(f"[skip] disturb={disturb} metric={metric} block_size={b}: no rows")
                    continue

                # One plot per (disturb, metric, block_size) with multiple method curves.
                fig = plt.figure(figsize=(9, 5))
                ax = plt.gca()

                present = set()

                for method in methods:
                    sub = df_b[df_b["method"] == method].sort_values("param")
                    if sub.empty:
                        continue
                    present.add(method)
                    st = _STYLE_MAP[method]
                    ax.plot(
                        sub["param"],
                        sub[metric],
                        label=method,
                        color=st["color"],
                        marker=st["marker"],
                        linestyle=st["linestyle"],
                        linewidth=2.0,
                        markersize=4.0,
                    )

                # Diagnostics: if expected 12 but missing, print explicit list.
                if args.verbose:
                    missing_methods = [m for m in methods if m not in present]
                    if missing_methods:
                        print(
                            f"[warn] disturb={disturb} metric={metric} block_size={b}: "
                            f"missing {len(missing_methods)} methods -> {missing_methods}"
                        )

                ax.set_title(f"Robustness curve | {disturb} | {metric.upper()} | block_size={b}")
                ax.set_xlabel(param_xlabel.get(str(disturb), "param"))
                ax.set_ylabel("PSNR (dB)" if metric == "psnr" else "SSIM")
                ax.grid(True, alpha=0.3)

                ax.legend(fontsize=8, ncol=1, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
                plt.tight_layout(rect=[0, 0, 0.78, 1])

                fname = f"curve_{disturb}_{metric}_block_size={int(b)}.png"
                out_path = out_dir / fname
                plt.savefig(out_path, dpi=int(args.dpi))
                plt.close(fig)
                n_written += 1

    print(f"Wrote robustness curves: {n_written} figure(s) -> {out_dir}")


if __name__ == "__main__":
    main()
