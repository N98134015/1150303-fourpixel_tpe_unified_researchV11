#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_paper_style_figures.py  (legacy helper)

Purpose
-------
Generate paper/robustness-style figures from the aggregated CSV outputs produced by
experiments/run_comprehensive_experiment.py.

This script is intentionally **robust** to slightly different CSV schemas between project versions:
- It prefers *_mean.csv (e.g., cpa_mean.csv), but can fall back to the raw *.csv and compute means.
- It performs case-insensitive column matching (e.g., Entropy vs entropy).
- It prints a clear "why skipped" message for every plot that cannot be produced.

Expected inputs under --in-dir
------------------------------
runtime_mean.csv (or runtime.csv)
security_mean.csv (or security.csv)
thumbnail_mean.csv (or thumbnail.csv)
cpa_mean.csv (or cpa.csv)
keysens_mean.csv (or keysens.csv)

Key outputs (requested figures)
-------------------------------
cpa_cpa_npcr_diff.png
cpa_cpa_npcr_global.png
cpa_cpa_uaci_diff.png
cpa_cpa_uaci_global.png
disrupt_ssim.png
keysens_keysens_npcr.png
keysens_keysens_uaci.png

Plus runtime + optional auxiliary plots if available.

Usage
-----
python experiments/_legacy/plot_paper_style_figures.py \
  --in-dir out/grid_run --out-dir out/grid_run/fig_robust --verbose
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt


# -----------------------------
# IO helpers
# -----------------------------
def _col_lut(df: pd.DataFrame) -> Dict[str, str]:
    """Lowercased column-name lookup table."""
    return {str(c).strip().lower(): str(c) for c in df.columns}


def find_col(df: pd.DataFrame, *candidates: str) -> Optional[str]:
    """Return the first existing column name in df matching any candidate (case-insensitive)."""
    lut = _col_lut(df)
    for cand in candidates:
        key = str(cand).strip().lower()
        if key in lut:
            return lut[key]
    return None


def read_csv_safe(path: Path, verbose: bool = False) -> pd.DataFrame:
    if not path.exists():
        if verbose:
            print(f"[skip] missing file: {path}")
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        if verbose:
            print(f"[ok] loaded: {path.name}  shape={df.shape}")
        return df
    except Exception as e:
        if verbose:
            print(f"[err] failed reading {path}: {e}")
        return pd.DataFrame()


def compute_mean_from_raw(raw: pd.DataFrame, group_cols: Sequence[str], verbose: bool = False) -> pd.DataFrame:
    """
    Compute mean aggregation over numeric columns grouped by group_cols (that exist in raw).

    This is a safety net when *_mean.csv is missing but the raw *.csv exists.
    """
    if raw.empty:
        return pd.DataFrame()
    gcols = [c for c in group_cols if c in raw.columns]
    if not gcols:
        if verbose:
            print(f"[warn] cannot aggregate: none of group cols exist. need one of {list(group_cols)}")
        return pd.DataFrame()

    # Keep only numeric columns for mean aggregation
    num_cols = raw.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        if verbose:
            print("[warn] cannot aggregate: no numeric columns found.")
        return pd.DataFrame()

    out = raw.groupby(gcols, dropna=False)[num_cols].mean().reset_index()
    if verbose:
        print(f"[ok] aggregated mean from raw: grouped_by={gcols} -> shape={out.shape}")
    return out


def load_mean_or_raw(
    in_dir: Path,
    stem: str,
    group_cols: Sequence[str],
    verbose: bool = False,
) -> Tuple[pd.DataFrame, str]:
    """
    Prefer {stem}_mean.csv, otherwise fall back to {stem}.csv and compute means.

    Returns (df, source_tag).
    """
    mean_path = in_dir / f"{stem}_mean.csv"
    df = read_csv_safe(mean_path, verbose=verbose)
    if not df.empty:
        return df, mean_path.name

    raw_path = in_dir / f"{stem}.csv"
    raw = read_csv_safe(raw_path, verbose=verbose)
    if raw.empty:
        return pd.DataFrame(), "missing"

    df_mean = compute_mean_from_raw(raw, group_cols=group_cols, verbose=verbose)
    return df_mean, raw_path.name


# -----------------------------
# Plotting
# -----------------------------
# -----------------------------
# Plot styling (12-line friendly)
# -----------------------------
# Motivation:
# - Matplotlib default color cycle has 10 colors; with 12 curves, colors repeat.
# - Some default hues are perceptually too close for careful comparison.
#
# We therefore use an explicit, high-contrast 12-color palette + distinct markers,
# and keep a *global* mapping so the same method label keeps the same style
# across all generated figures in one run.

# 12-color palette (hand-picked for contrast; reasonably color-blind friendly).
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
_LINESTYLES = ["-", "--", "-.", ":"]

# Global label -> style mapping (keeps consistency across multiple figures)
_STYLE_MAP: Dict[str, Dict[str, str]] = {}


def _ensure_style_for_labels(labels: Sequence[str]) -> None:
    """Assign deterministic (color, marker, linestyle) for any unseen label."""
    global _STYLE_MAP
    for lab in sorted(set(labels)):
        if lab in _STYLE_MAP:
            continue
        idx = len(_STYLE_MAP)
        _STYLE_MAP[lab] = {
            "color": _PALETTE_12[idx % len(_PALETTE_12)],
            "marker": _MARKERS_12[idx % len(_MARKERS_12)],
            "linestyle": _LINESTYLES[(idx // len(_MARKERS_12)) % len(_LINESTYLES)],
        }


def plot_curves(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    out_path: Path,
    title: str,
    y_label: str,
    group_cols: Sequence[str] = ("spe_mode", "key_kind", "perm_kind"),
    verbose: bool = False,
    *,
    legend_outside: bool = True,
    annotate_lines: bool = False,
) -> bool:
    """
    Generic grouped curve plot (x = block_size, y = metric).

    Changes vs the legacy version:
    - Explicit 12-color palette + markers to avoid ambiguous curves.
    - Optional inline annotation at curve endpoints.
    - Legend placed outside by default (prevents covering data).

    Returns True if plot saved.
    """
    if df.empty:
        if verbose:
            print(f"[skip] {out_path.name}: dataframe empty")
        return False

    # Resolve real column names (case-insensitive)
    x_real = find_col(df, x_col)
    y_real = find_col(df, y_col)
    if x_real is None or y_real is None:
        if verbose:
            print(
                f"[skip] {out_path.name}: missing column(s) x={x_col} y={y_col} "
                f"(have={list(df.columns)[:12]}{'...' if len(df.columns)>12 else ''})"
            )
        return False

    df_plot = df.copy()

    # Ensure grouping columns exist; if missing, synthesize as 'None'
    real_group_cols: List[str] = []
    for gc in group_cols:
        gc_real = find_col(df_plot, gc)
        if gc_real is None:
            df_plot[gc] = "None"
            real_group_cols.append(gc)
        else:
            real_group_cols.append(gc_real)

    # Sort for stable lines
    sort_cols = list(real_group_cols) + [x_real]
    df_plot = df_plot.sort_values(sort_cols)

    # Pre-collect groups so we can build a consistent style map.
    groups: List[Tuple[str, pd.DataFrame]] = []
    for gvals, sub in df_plot.groupby(real_group_cols, dropna=False):
        if not isinstance(gvals, tuple):
            gvals = (gvals,)
        label = "/".join(str(v) for v in gvals)
        groups.append((label, sub))

    if not groups:
        if verbose:
            print(f"[skip] {out_path.name}: no groups after grouping by {real_group_cols}")
        return False

    labels = [lab for lab, _ in groups]
    _ensure_style_for_labels(labels)

    # Stable draw order: sort by label text (deterministic across runs)
    groups.sort(key=lambda t: t[0])

    plt.figure(figsize=(9, 5))
    ax = plt.gca()

    for label, sub in groups:
        st = _STYLE_MAP[label]
        ax.plot(
            sub[x_real],
            sub[y_real],
            marker=st["marker"],
            linestyle=st["linestyle"],
            color=st["color"],
            linewidth=2.0,
            markersize=4.0,
            label=label,
        )

        if annotate_lines:
            # Inline label near the last point (helps when curves overlap).
            try:
                x_last = sub[x_real].iloc[-1]
                y_last = sub[y_real].iloc[-1]
                ax.text(
                    float(x_last),
                    float(y_last),
                    f" {label}",
                    color=st["color"],
                    fontsize=7,
                    va="center",
                    ha="left",
                )
            except Exception:
                pass

    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)

    if legend_outside:
        ax.legend(fontsize=8, ncol=1, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
        plt.tight_layout(rect=[0, 0, 0.78, 1])
    else:
        ax.legend(fontsize=8, ncol=2, loc="best")
        plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()

    if verbose:
        print(f"[save] {out_path}")
    return True
# -----------------------------
# Main
# -----------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="Directory containing *_mean.csv (or raw *.csv).")
    ap.add_argument("--out-dir", required=True, help="Directory to write figures.")
    ap.add_argument("--verbose", action="store_true", help="Print detailed diagnostics.")
    ap.add_argument("--annotate-lines", action="store_true", help="在每條曲線的最後一個點旁邊做 inline 標註（當曲線重疊時更容易辨識）")
    ap.add_argument("--legend-inside", action="store_true", help="將 legend 放回圖內（預設放在圖外右側，避免遮住曲線）")
    args = ap.parse_args()

    legend_outside = not bool(getattr(args, 'legend_inside', False))
    annotate_lines = bool(getattr(args, 'annotate_lines', False))

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    verbose = bool(args.verbose)

    if verbose:
        print(f"== plot_paper_style_figures ==")
        print(f"in_dir : {in_dir}")
        print(f"out_dir: {out_dir}")

    group_cols = ("spe_mode", "block_size", "key_kind", "perm_kind")

    # Load mean (or compute mean from raw) tables
    df_runtime, src_runtime = load_mean_or_raw(in_dir, "runtime", group_cols, verbose=verbose)
    df_security, src_security = load_mean_or_raw(in_dir, "security", group_cols, verbose=verbose)
    df_cpa, src_cpa = load_mean_or_raw(in_dir, "cpa", group_cols, verbose=verbose)
    df_keysens, src_keysens = load_mean_or_raw(in_dir, "keysens", group_cols, verbose=verbose)
    df_thumb, src_thumb = load_mean_or_raw(in_dir, "thumbnail", group_cols, verbose=verbose)

    if verbose:
        print("\n-- Sources --")
        print(f"runtime  : {src_runtime}")
        print(f"security : {src_security}")
        print(f"cpa      : {src_cpa}")
        print(f"keysens  : {src_keysens}")
        print(f"thumbnail: {src_thumb}")
        print("-----------\n")

    # Runtime plots
    plot_curves(
        df_runtime, "block_size", "encrypt_ms",
        out_dir / "runtime_encrypt_ms.png",
        "Encrypt Time", "encrypt_ms", verbose=verbose,
        legend_outside=legend_outside,
        annotate_lines=annotate_lines,
    )
    plot_curves(
        df_runtime, "block_size", "decrypt_ms",
        out_dir / "runtime_decrypt_ms.png",
        "Decrypt Time", "decrypt_ms", verbose=verbose,
        legend_outside=legend_outside,
        annotate_lines=annotate_lines,
    )

    # CPA (requested 4 plots)
    #for y in ["cpa_npcr_diff", "cpa_npcr_global", "cpa_uaci_diff", "cpa_uaci_global"]:
    for y in [
        "Entropy",
        "Corr_H", "Corr_V", "Corr_D",
        # Reviewer-requested quantitative histogram uniformity indicators
        "hist_chi_square",
        "hist_chi_pvalue",
    ]:
    
        out_path = out_dir / f"cpa_{y}.png"  # -> cpa_cpa_npcr_diff.png, etc.
        plot_curves(
            df_cpa, "block_size", y,
            out_path,
            f"CPA: {y}", y, verbose=verbose,
        legend_outside=legend_outside,
        annotate_lines=annotate_lines,
        )

    # Key sensitivity (requested 2 plots)
    for y in ["keysens_npcr", "keysens_uaci"]:
        out_path = out_dir / f"keysens_{y}.png"  # -> keysens_keysens_npcr.png, etc.
        plot_curves(
            df_keysens, "block_size", y,
            out_path,
            f"KeySens: {y}", y, verbose=verbose,
        legend_outside=legend_outside,
        annotate_lines=annotate_lines,
        )

    # Disruption SSIM (requested 1 plot)
    # Depending on project version, the column may live in security_mean.csv OR thumbnail_mean.csv.
    # We try security first, then thumbnail.
    disrupt_col_sec = find_col(df_security, "disrupt_ssim")
    disrupt_col_th = find_col(df_thumb, "disrupt_ssim")

    if disrupt_col_sec is not None:
        plot_curves(
            df_security, "block_size", "disrupt_ssim",
            out_dir / "disrupt_ssim.png",
            "Disruption SSIM", "SSIM", verbose=verbose,
        legend_outside=legend_outside,
        annotate_lines=annotate_lines,
        )
    elif disrupt_col_th is not None:
        plot_curves(
            df_thumb, "block_size", "disrupt_ssim",
            out_dir / "disrupt_ssim.png",
            "Disruption SSIM", "SSIM", verbose=verbose,
        legend_outside=legend_outside,
        annotate_lines=annotate_lines,
        )
    else:
        if verbose:
            print("[skip] disrupt_ssim.png: column disrupt_ssim not found in security/thumbnail tables")

    # (Optional) keep classic security/thumbnail plots for convenience (won't affect requested 7 figures)
    # Security: entropy + correlations
    for y in ["Entropy", "Corr_H", "Corr_V", "Corr_D"]:
        out_path = out_dir / f"security_{y}.png"
        plot_curves(df_security, "block_size", y, out_path, f"Security: {y}", y, verbose=verbose)

    # Thumbnail SSIM if available
    plot_curves(
        df_thumb, "block_size", "thumb_ssim",
        out_dir / "thumbnail_thumb_ssim.png",
        "Thumbnail SSIM", "SSIM", verbose=verbose,
        legend_outside=legend_outside,
        annotate_lines=annotate_lines,
    )

    if verbose:
        print("\n[done] figure generation completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
