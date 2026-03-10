#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""experiments/_legacy/plot_robustness_curves_fixed_v4.py

修正說明 (Fixes applied):
1. [Label] 修正 _direct_label_right 演算法，解決標籤黏在一起的問題。
2. [Whitespace] 修正 plt.savefig 加入 bbox_inches='tight'，自動裁切下方多餘留白。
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


# -----------------------------
# Label abbreviations
# -----------------------------
_ABBR = {
    "logistic": "log",
    "mcml": "mcml",
    "ijcml": "ij",
    "3px": "3px",
    "4px": "4px",
}


def _abbr_token(tok: str) -> str:
    t = str(tok)
    return _ABBR.get(t, t)


def _label_transform(label: str, style: str) -> str:
    if style == "full":
        return label
    return "/".join(_abbr_token(t) for t in str(label).split("/"))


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


def _direct_label_right(
    ax: plt.Axes,
    endpoints: Dict[str, Tuple[float, float]],
    *,
    label_fontsize: int = 8,
    x_pad_ratio: float = 0.03,
    y_pad_ratio: float = 0.02,
    line_width: float = 1.0,
) -> None:
    """Draw direct labels at the right side of the plot.
    Uses stacking algorithm to ensure separation.
    """
    if not endpoints:
        return

    ax.relim()
    ax.autoscale_view()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    
    xr = x1 - x0
    yr = y1 - y0
    if xr <= 0: xr = 1.0
    if yr <= 0: yr = 1.0    

    # Expand Y limits slightly
    y_pad = yr * float(y_pad_ratio)
    y0e, y1e = y0 - y_pad, y1 + y_pad
    ax.set_ylim(y0e, y1e)

    # Re-read limits
    y0, y1 = ax.get_ylim()
    y_range = y1 - y0

    # Expand X limits for text space
    x_pad = xr * x_pad_ratio
    x_text = x1 + x_pad
    # Give enough space for labels on the right
    ax.set_xlim(x0, x_text + x_pad * 4.0) 

    items = []
    for label, (x, y) in endpoints.items():
        st = _STYLE_MAP.get(label, {"color": "black"})
        items.append({
            "x_end": x,
            "y_end": y,
            "text": label,
            "color": st["color"]
        })

    # Sort by Y-coordinate (bottom to top)
    items.sort(key=lambda d: float(d["y_end"]))

    # Minimum separation logic (Global allocation)
    dy_min = y_range / (len(items) + 2)

    y_texts: List[float] = []
    for it in items:
        y = float(it["y_end"])
        if y_texts:
            y = max(y, y_texts[-1] + dy_min)
        y_texts.append(y)

    # Handle Overflow/Underflow
    overflow = y_texts[-1] - y1
    if overflow > 0:
        y_texts = [y - overflow for y in y_texts]

    under = y0 - y_texts[0]
    if under > 0:
        y_texts = [y + under for y in y_texts]

    # Draw
    for it, y_t in zip(items, y_texts):
        x_e = float(it["x_end"])
        y_e = float(it["y_end"])
        txt = str(it["text"])
        col = str(it["color"])

        ax.plot([x_e, x_text], [y_e, y_t], color=col, linewidth=line_width, alpha=0.7)
        ax.text(
            x_text, 
            y_t, 
            txt, 
            color=col, 
            fontsize=label_fontsize, 
            va="center", 
            ha="left"
        )


def _require_single_value_or_filter(df: pd.DataFrame, col: str, selected: Optional[str]) -> pd.DataFrame:
    if col not in df.columns:
        return df
    if selected is not None:
        df2 = df[df[col].astype(str) == str(selected)].copy()
        if df2.empty:
            raise SystemExit(f"Filter {col}={selected} produced empty dataframe.")
        return df2
    uniq = sorted(df[col].astype(str).unique())
    if len(uniq) > 1:
        raise SystemExit(
            f"robustness_mean.csv contains multiple '{col}' values: {uniq}. "
            f"Please specify --{col.replace('_','-')} <value>."
        )
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="grid output dir containing robustness_mean.csv")
    ap.add_argument("--out-dir", required=True)

    ap.add_argument("--annotate-lines", action="store_true", help="啟用右側標籤")
    ap.add_argument("--legend", choices=["inside", "bottom", "right", "none"], default="bottom")
    ap.add_argument("--label-style", choices=["short", "full"], default="short")

    ap.add_argument("--metrics", nargs="+", choices=["psnr", "ssim"], default=None)
    ap.add_argument("--disturbs", nargs="+", default=None)
    ap.add_argument("--block-sizes", nargs="+", type=int, default=None)

    # Disambiguation
    ap.add_argument("--key-mode", default=None)
    ap.add_argument("--perm-seed-mode", default=None)
    ap.add_argument("--channel-mode", default=None)
    # Deprecated
    ap.add_argument("--metric", choices=["psnr", "ssim"], default=None)

    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)

    csv_path = in_dir / "robustness_mean.csv"
    if not csv_path.exists():
        raise SystemExit(f"Missing: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise SystemExit(f"Empty CSV: {csv_path}")

    df = _require_single_value_or_filter(df, "key_mode", args.key_mode)
    df = _require_single_value_or_filter(df, "perm_seed_mode", args.perm_seed_mode)
    df = _require_single_value_or_filter(df, "channel_mode", args.channel_mode)

    if args.metrics is not None:
        metrics = list(args.metrics)
    elif args.metric is not None:
        metrics = [args.metric]
    else:
        metrics = ["psnr", "ssim"]

    disturbs = list(args.disturbs) if args.disturbs is not None else sorted(df["disturb"].astype(str).unique())
    block_sizes = list(args.block_sizes) if args.block_sizes is not None else sorted(df["block_size"].astype(int).unique())

    df = df.copy()
    if "spe_mode" not in df.columns:
        pass # assume columns exist
        
    df["method_full"] = df["spe_mode"].astype(str) + "/" + df["key_kind"].astype(str) + "/" + df["perm_kind"].astype(str)
    df["method"] = df["method_full"].apply(lambda s: _label_transform(s, args.label_style))

    df["_param_num"] = pd.to_numeric(df["param"], errors="coerce")
    df = df[df["_param_num"].notna()].copy()

    methods = sorted(df["method"].unique())
    _ensure_style_for_labels(methods)

    param_xlabel = {
        "crop": "crop fraction",
        "gaussian": "sigma",
        "jpeg": "JPEG quality",
        "saltpepper": "salt&pepper prob",
    }

    n_written = 0

    for disturb in disturbs:
        df_d = df[df["disturb"].astype(str) == str(disturb)]
        if df_d.empty: continue

        for metric in metrics:
            for b in block_sizes:
                df_b = df_d[df_d["block_size"].astype(int) == int(b)]
                if df_b.empty: continue

                fig = plt.figure(figsize=(9, 5))
                ax = plt.gca()

                endpoints: Dict[str, Tuple[float, float]] = {}

                for method in methods:
                    sub = df_b[df_b["method"] == method].sort_values("_param_num")
                    if sub.empty: continue
                    
                    st = _STYLE_MAP[method]
                    ax.plot(
                        sub["_param_num"],
                        sub[metric],
                        label=method,
                        color=st["color"],
                        marker=st["marker"],
                        linestyle=st["linestyle"],
                        linewidth=2.0,
                        markersize=4.0,
                    )

                    try:
                        x_last = float(sub["_param_num"].iloc[-1])
                        y_last = float(sub[metric].iloc[-1])
                        endpoints[method] = (x_last, y_last)
                    except Exception:
                        pass

                ax.set_title(f"Robustness curve | {disturb} | {metric.upper()} | block_size={b}")
                ax.set_xlabel(param_xlabel.get(str(disturb), "param"))
                ax.set_ylabel("PSNR (dB)" if metric == "psnr" else "SSIM")
                ax.grid(True, alpha=0.3)

                if args.annotate_lines:
                    _direct_label_right(ax, endpoints, label_fontsize=8)

                # Layout Adjustment Logic
                if args.legend == "inside":
                    ax.legend(fontsize=8, ncol=2, loc="best", frameon=True)
                    plt.tight_layout()
                elif args.legend == "bottom":
                    # Reduced bbox_to_anchor offset to bring legend closer
                    ax.legend(
                        fontsize=8,
                        ncol=3,
                        loc="upper center",
                        bbox_to_anchor=(0.5, -0.15),
                        frameon=True,
                    )
                    # Relaxed rect: only reserve small bottom margin, let bbox_inches='tight' do the rest
                    plt.tight_layout(rect=[0, 0.05, 1, 1])
                elif args.legend == "right":
                    ax.legend(
                        fontsize=8,
                        ncol=1,
                        loc="upper left",
                        bbox_to_anchor=(1.02, 1.0),
                        borderaxespad=0.0,
                        frameon=True,
                    )
                    plt.tight_layout(rect=[0, 0, 0.78, 1])
                else:
                    plt.tight_layout()

                fname = f"curve_{disturb}_{metric}_block_size={int(b)}.png"
                out_path = out_dir / fname
                # [Fix] Use bbox_inches='tight' to trim white space
                plt.savefig(out_path, dpi=int(args.dpi), bbox_inches='tight', pad_inches=0.05)
                plt.close(fig)
                n_written += 1

    print(f"Wrote robustness curves: {n_written} figure(s) -> {out_dir}")


if __name__ == "__main__":
    main()