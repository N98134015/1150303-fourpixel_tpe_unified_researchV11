#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""experiments/_legacy/plot_robustness_curves.py (fixed)

此腳本的任務：把 robustness_mean.csv 依照
  (disturb, metric, block_size)
彙整成「一張圖 12 條線（method）」的比較圖。

您先前遇到的核心問題（事實依據）
--------------------------------
A) 舊版腳本以 group_cols = [disturb,spe_mode,key_kind,perm_kind,block_size] 分組
   -> 每張圖只剩單一 method（單條線）。

B) 您本次回報：curve_jpeg_psnr_block_size=* 只有 3px、沒有 4px。
   這個現象若「robustness_mean.csv 本身就沒有 spe_mode=4px & disturb=jpeg 的資料」
   會必然發生。

   在您提供的 experiments/run_comprehensive_experiment.py 中，eval_robustness() 對 4px
   的 jpeg 有明確分支：
   - 只有在 --robust-cipher-as-u8 開啟（cipher_as_u8=True）時，才會計算 disturb='jpeg'
   - 否則（4px int16 原生路徑）會跳過 jpeg 並 return rows

   因此：如果您產生 robustness_mean.csv 時沒有加 --robust-cipher-as-u8，
   那麼所有 jpeg 圖都只會有 3px 線。

使用方式
--------
python plot_robustness_curves_fixed.py \
  --in-dir out/grid_run \
  --out-dir out/grid_run/fig_robust \
  --legend bottom --verbose

輸出
----
curve_{disturb}_{metric}_block_size={B}.png
例如：curve_crop_ssim_block_size=32.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Optional

import pandas as pd

import matplotlib
matplotlib.use("Agg")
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
    for lab in sorted(set(labels)):
        if lab in _STYLE_MAP:
            continue
        idx = len(_STYLE_MAP)
        _STYLE_MAP[lab] = {
            "color": _PALETTE_12[idx % len(_PALETTE_12)],
            "marker": _MARKERS_12[idx % len(_MARKERS_12)],
            "linestyle": "-",
        }


def _require_single_value_or_filter(df: pd.DataFrame, col: str, selected: Optional[str]) -> pd.DataFrame:
    """避免把不同實驗設定混在同一張圖。"""
    if col not in df.columns:
        return df

    if selected is not None:
        df2 = df[df[col].astype(str) == str(selected)].copy()
        if df2.empty:
            raise SystemExit(
                f"Filter {col}={selected} produced empty dataframe. Available: {sorted(df[col].astype(str).unique())}"
            )
        return df2

    uniq = sorted(df[col].astype(str).unique())
    if len(uniq) > 1:
        raise SystemExit(
            f"robustness_mean.csv contains multiple '{col}' values: {uniq}. "
            f"Please specify --{col.replace('_','-')} <value> to avoid mixing settings."
        )
    return df


def _draw_legend(ax: plt.Axes, mode: str) -> None:
    if mode == "none":
        return
    if mode == "inside":
        ax.legend(fontsize=8, ncol=2, loc="best", frameon=True)
        return
    if mode == "right":
        ax.legend(fontsize=8, ncol=1, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, frameon=True)
        plt.tight_layout(rect=[0, 0, 0.78, 1])
        return
    if mode == "bottom":
        ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=True)
        plt.tight_layout(rect=[0, 0.18, 1, 1])
        return
    raise ValueError(f"Unknown legend mode: {mode}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="grid output dir containing robustness_mean.csv")
    ap.add_argument("--out-dir", required=True)

    ap.add_argument("--metric", choices=["psnr", "ssim"], default=None, help="(deprecated) plot only one metric")
    ap.add_argument("--metrics", nargs="+", choices=["psnr", "ssim"], default=None)
    ap.add_argument("--disturbs", nargs="+", default=None)
    ap.add_argument("--block-sizes", nargs="+", type=int, default=None)

    ap.add_argument("--key-mode", default=None)
    ap.add_argument("--perm-seed-mode", default=None)
    ap.add_argument("--channel-mode", default=None)

    ap.add_argument("--legend", choices=["inside", "bottom", "right", "none"], default="bottom")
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

    # Determine metrics.
    if args.metrics is not None:
        metrics = list(args.metrics)
    elif args.metric is not None:
        metrics = [args.metric]
    else:
        metrics = ["psnr", "ssim"]

    disturbs = list(args.disturbs) if args.disturbs is not None else sorted(df["disturb"].astype(str).unique())
    block_sizes = list(args.block_sizes) if args.block_sizes is not None else sorted(df["block_size"].astype(int).unique())

    df = df.copy()
    df["method"] = df["spe_mode"].astype(str) + "/" + df["key_kind"].astype(str) + "/" + df["perm_kind"].astype(str)

    methods = sorted(df["method"].unique())
    _ensure_style_for_labels(methods)

    if args.verbose:
        print(f"[info] methods ({len(methods)}): {methods}")
        print(f"[info] disturbs: {disturbs}")
        print(f"[info] block_sizes: {block_sizes}")
        print(f"[info] metrics: {metrics}")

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

                fig = plt.figure(figsize=(9, 5))
                ax = plt.gca()

                present: set[str] = set()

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

                if args.verbose:
                    missing_methods = [m for m in methods if m not in present]
                    if missing_methods:
                        print(
                            f"[warn] disturb={disturb} metric={metric} block_size={b}: "
                            f"missing {len(missing_methods)} methods -> {missing_methods}"
                        )

                    # Extra, targeted hint for the exact issue you reported.
                    if str(disturb) == "jpeg":
                        has_3px = any(m.startswith("3px/") for m in present)
                        has_4px = any(m.startswith("4px/") for m in present)
                        if has_3px and (not has_4px):
                            print(
                                "[hint] jpeg plots have 3px but no 4px. "
                                "According to run_comprehensive_experiment.py, 4px JPEG robustness is only produced when "
                                "the experiment is run with --robust-cipher-as-u8. "
                                "Please regenerate robustness_mean.csv with that flag if you want 4px JPEG curves."
                            )

                ax.set_title(f"Robustness curve | {disturb} | {metric.upper()} | block_size={b}")
                ax.set_xlabel(param_xlabel.get(str(disturb), "param"))
                ax.set_ylabel("PSNR (dB)" if metric == "psnr" else "SSIM")
                ax.grid(True, alpha=0.3)

                _draw_legend(ax, str(args.legend))
                if str(args.legend) in {"none", "inside"}:
                    plt.tight_layout()

                fname = f"curve_{disturb}_{metric}_block_size={int(b)}.png"
                out_path = out_dir / fname
                plt.savefig(out_path, dpi=int(args.dpi))
                plt.close(fig)
                n_written += 1

    print(f"Wrote robustness curves: {n_written} figure(s) -> {out_dir}")


if __name__ == "__main__":
    main()
