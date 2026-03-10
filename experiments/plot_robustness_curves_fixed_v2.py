#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plot_robustness_curves_fixed.py (labeling-enhanced)

本腳本用於繪製 robustness curves（抗攻擊/抗擾動曲線），輸入為 out/grid_run/robustness_mean.csv。

相對於您先前版本，本版重點在「可讀性」：
1) 12 條曲線（3px/4px × key_kind(2) × perm_kind(3)）提供固定且高對比的 12 色 + 12 marker。
2) 提供更合理的 label/legend 版面配置，避免「圖外 legend 造成右側大片空白」。
3) 提供 --annotate-lines：使用「右側對齊、避免重疊」的 direct labeling，
   對於曲線高度重疊（尤其是 SSIM 接近 1 或 PSNR 非常接近）時，能確保每條線都能被辨識。

輸出
----
- curve_{disturb}_{metric}_block_size={B}.png
  例如：curve_crop_psnr_block_size=32.png

建議用法
--------
# (A) 最省空間：legend 放圖內下方（預設）
python plot_robustness_curves_fixed.py --in-dir out/grid_run --out-dir out/grid_run/fig_robust

# (B) 最容易辨識：右側 direct label + 不顯示 legend
python plot_robustness_curves_fixed.py --in-dir out/grid_run --out-dir out/grid_run/fig_robust \
  --annotate-lines --legend none --label-style short

# (C) 兩者都要：下方 legend + 右側 direct label（資訊完整但版面較滿）
python plot_robustness_curves_fixed.py --in-dir out/grid_run --out-dir out/grid_run/fig_robust \
  --annotate-lines --legend bottom --label-style short

注意
----
- 若 robustness_mean.csv 同時包含多個 key_mode / perm_seed_mode / channel_mode，
  本腳本會要求您用參數過濾，避免把不同設定混在同一張圖。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Optional, Tuple

import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt


# -----------------------------
# 12-line friendly styling
# -----------------------------

# 12-color palette (high contrast, reasonably color-blind friendly)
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

# Stable method ordering (so colors stay consistent across figures)
_SPE_ORDER = ["3px", "4px"]
_KEY_ORDER = ["logistic", "mcml"]
_PERM_ORDER = ["ijcml", "logistic", "mcml"]

_ABBR = {
    "logistic": "log",
    "ijcml": "ij",
    "mcml": "mcml",
    "cml": "cml",
    "chacha20": "c20",
}


def _abbr_token(x: str) -> str:
    s = str(x).strip()
    return _ABBR.get(s.lower(), s)


def _format_label(method_full: str, label_style: str) -> str:
    """method_full: '3px/logistic/ijcml'."""
    if label_style == "full":
        return method_full
    parts = [p.strip() for p in str(method_full).split("/")]
    return "/".join(_abbr_token(p) for p in parts)


def _method_order_from_df(methods_present: Sequence[str]) -> List[str]:
    """Return a stable ordered list of methods; append any unexpected methods at the end."""
    expected = [f"{s}/{k}/{p}" for s in _SPE_ORDER for k in _KEY_ORDER for p in _PERM_ORDER]
    present_set = set(methods_present)
    ordered = [m for m in expected if m in present_set]
    # Append any extra methods (should not happen in your design, but keep robust)
    extras = sorted([m for m in methods_present if m not in set(ordered)])
    ordered.extend(extras)
    return ordered


def _build_style_map(method_order: Sequence[str]) -> Dict[str, Dict[str, str]]:
    style_map: Dict[str, Dict[str, str]] = {}
    for idx, m in enumerate(method_order):
        style_map[m] = {
            "color": _PALETTE_12[idx % len(_PALETTE_12)],
            "marker": _MARKERS_12[idx % len(_MARKERS_12)],
            "linestyle": "-",  # solid; marker provides extra separation
        }
    return style_map


# -----------------------------
# Legend / labeling utilities
# -----------------------------

def _apply_legend(fig: plt.Figure, ax: plt.Axes, legend_mode: str, *, ncol: int = 3, fontsize: int = 8) -> None:
    if legend_mode == "none":
        return

    if legend_mode == "right":
        ax.legend(fontsize=fontsize, ncol=1, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
        fig.tight_layout(rect=[0, 0, 0.78, 1])
        return

    if legend_mode == "inside":
        ax.legend(fontsize=fontsize, ncol=ncol, loc="best", framealpha=0.9)
        fig.tight_layout()
        return

    # bottom (default): inside bottom-center to avoid wasting right-side canvas.
    if legend_mode == "bottom":
        ax.legend(
            fontsize=fontsize,
            ncol=ncol,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.02),
            framealpha=0.9,
        )
        fig.tight_layout()
        return

    raise ValueError(f"Unknown legend_mode: {legend_mode}")


def _direct_label_right(
    ax: plt.Axes,
    endpoints: List[Tuple[float, float, str, str]],
    *,
    fontsize: int = 8,
    x_pad_ratio: float = 0.05,
    min_dy_ratio: float = 0.03,
    connector_lw: float = 0.8,
) -> None:
    """Non-overlapping right-side direct labels.

    endpoints: list of (x_end, y_end, text, color)
    """
    if not endpoints:
        return

    # Ensure axes limits reflect plotted data.
    ax.relim()
    ax.autoscale_view()

    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()

    x_rng = x_max - x_min
    if x_rng == 0:
        x_rng = 1.0

    y_rng = y_max - y_min
    if y_rng == 0:
        y_rng = 1.0

    x_text = x_max + x_rng * x_pad_ratio

    # Sort by y_end, then spread labels to avoid overlap.
    pts = sorted(endpoints, key=lambda t: float(t[1]))  # by y_end
    min_dy = y_rng * float(min_dy_ratio)

    y_texts: List[float] = []
    for _, y_end, _, _ in pts:
        y = float(y_end)
        if not y_texts:
            y_texts.append(y)
        else:
            y_texts.append(max(y, y_texts[-1] + min_dy))

    # If labels exceed y_max, shift them back down.
    overflow = y_texts[-1] - y_max
    if overflow > 0:
        y_texts = [y - overflow for y in y_texts]

    # If labels go below y_min, shift up.
    under = y_min - y_texts[0]
    if under > 0:
        y_texts = [y + under for y in y_texts]

    # Expand xlim to make room for labels.
    ax.set_xlim(x_min, x_max + x_rng * (x_pad_ratio + 0.25))

    # Draw labels and connectors.
    for (x_end, y_end, text, color), y_t in zip(pts, y_texts):
        ax.plot([x_end, x_text], [y_end, y_t], color=color, linewidth=connector_lw, alpha=0.8)
        ax.text(
            x_text,
            y_t,
            text,
            color=color,
            fontsize=fontsize,
            va="center",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75),
        )


# -----------------------------
# CSV filtering guard
# -----------------------------

def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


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
            raise SystemExit(
                f"Filter {col}={selected} produced empty dataframe. "
                f"Available: {sorted(df[col].astype(str).unique())}"
            )
        return df2

    uniq = sorted(df[col].astype(str).unique())
    if len(uniq) > 1:
        raise SystemExit(
            f"robustness_mean.csv contains multiple '{col}' values: {uniq}. "
            f"Please specify --{col.replace('_','-')} <value> to avoid mixing settings."
        )
    return df


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="grid output dir containing robustness_mean.csv")
    ap.add_argument("--out-dir", required=True)

    # Backward compatible flag: old script had --metric.
    ap.add_argument("--metric", choices=["psnr", "ssim"], default=None, help="(deprecated) plot only one metric")
    ap.add_argument("--metrics", nargs="+", choices=["psnr", "ssim"], default=None, help="plot one or both metrics (default: psnr ssim)")

    ap.add_argument("--disturbs", nargs="+", default=None, help="subset of disturbs to plot (default: all in CSV)")
    ap.add_argument("--block-sizes", nargs="+", type=int, default=None, help="subset of block sizes to plot (default: all in CSV)")

    # Disambiguation filters (important for rigor)
    ap.add_argument("--key-mode", default=None)
    ap.add_argument("--perm-seed-mode", default=None)
    ap.add_argument("--channel-mode", default=None)

    # Label / legend controls (aligned with paper-style figures)
    ap.add_argument("--annotate-lines", action="store_true", help="use right-side direct labeling (non-overlapping)")
    ap.add_argument("--legend", choices=["bottom", "inside", "right", "none"], default="bottom", help="legend placement")
    ap.add_argument("--legend-inside", action="store_true", help="(相容舊版) legend 放回圖內")
    ap.add_argument("--legend-cols", type=int, default=3, help="legend column count for bottom/inside")
    ap.add_argument("--legend-fontsize", type=int, default=8)
    ap.add_argument("--label-style", choices=["full", "short"], default="full", help="method label style")
    ap.add_argument("--label-fontsize", type=int, default=8, help="font size for direct labels")

    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    # Backward compatible override
    if getattr(args, "legend_inside", False):
        args.legend = "inside"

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

    # Determine metrics to plot.
    if args.metrics is not None:
        metrics = list(args.metrics)
    elif args.metric is not None:
        metrics = [args.metric]
    else:
        metrics = ["psnr", "ssim"]

    # Determine disturbs and block sizes.
    disturbs = list(args.disturbs) if args.disturbs is not None else sorted(df["disturb"].astype(str).unique())
    block_sizes = list(args.block_sizes) if args.block_sizes is not None else sorted(df["block_size"].astype(int).unique())

    # Build method id.
    df = df.copy()
    df["method_full"] = df["spe_mode"].astype(str) + "/" + df["key_kind"].astype(str) + "/" + df["perm_kind"].astype(str)

    methods_present = sorted(df["method_full"].unique())
    method_order = _method_order_from_df(methods_present)
    style_map = _build_style_map(method_order)

    if args.verbose:
        print(f"[info] methods_present ({len(methods_present)}): {methods_present}")
        print(f"[info] method_order   ({len(method_order)}): {method_order}")
        print(f"[info] disturbs: {disturbs}")
        print(f"[info] block_sizes: {block_sizes}")
        print(f"[info] metrics: {metrics}")
        for col in ["key_mode", "perm_seed_mode", "channel_mode"]:
            if col in df.columns:
                print(f"[info] {col}: {sorted(df[col].astype(str).unique())}")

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

                fig = plt.figure(figsize=(9, 5))
                ax = plt.gca()

                present: List[str] = []
                endpoints: List[Tuple[float, float, str, str]] = []

                for method_full in method_order:
                    sub = df_b[df_b["method_full"] == method_full].sort_values("param")
                    if sub.empty:
                        continue

                    present.append(method_full)

                    st = style_map.get(method_full, {"color": "#000000", "marker": "o", "linestyle": "-"})
                    label = _format_label(method_full, args.label_style)

                    ax.plot(
                        sub["param"],
                        sub[metric],
                        label=label,
                        color=st["color"],
                        marker=st["marker"],
                        linestyle=st["linestyle"],
                        linewidth=2.0,
                        markersize=4.0,
                    )

                    if args.annotate_lines:
                        try:
                            x_end = float(sub["param"].iloc[-1])
                            y_end = float(sub[metric].iloc[-1])
                            endpoints.append((x_end, y_end, label, st["color"]))
                        except Exception:
                            pass

                if args.verbose:
                    missing_methods = [m for m in method_order if m not in present]
                    if missing_methods:
                        print(
                            f"[warn] disturb={disturb} metric={metric} block_size={b}: "
                            f"missing {len(missing_methods)} methods -> {missing_methods}"
                        )

                ax.set_title(f"Robustness curve | {disturb} | {metric.upper()} | block_size={b}")
                ax.set_xlabel(param_xlabel.get(str(disturb), "param"))
                ax.set_ylabel("PSNR (dB)" if metric == "psnr" else "SSIM")
                ax.grid(True, alpha=0.3)

                # Direct labels first (they may expand xlim)
                if args.annotate_lines:
                    _direct_label_right(ax, endpoints, fontsize=int(args.label_fontsize))

                # Legend placement
                _apply_legend(
                    fig,
                    ax,
                    args.legend,
                    ncol=int(args.legend_cols),
                    fontsize=int(args.legend_fontsize),
                )

                fname = f"curve_{disturb}_{metric}_block_size={int(b)}.png"
                out_path = out_dir / fname
                fig.savefig(out_path, dpi=int(args.dpi))
                plt.close(fig)
                n_written += 1

    print(f"Wrote robustness curves: {n_written} figure(s) -> {out_dir}")


if __name__ == "__main__":
    main()
