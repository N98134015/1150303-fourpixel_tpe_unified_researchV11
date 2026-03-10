#!/usr/bin/env python3
"""Plot and annotate standout 4px points on key RawData scatter plots.

Scope
-----
This script is a *post-processing* tool. It does not touch the expensive experiment
stage (e.g., out/grid_run generation). It only reads already-produced CSVs:
  - security.csv
  - runtime.csv

Outputs
-------
It creates three standalone annotated figures:
  1) cost_benefit_adv4px_<tag>.png     (encrypt_ms vs Entropy)
  2) security_tradeoff_adv4px_<tag>.png (Entropy vs Corr_H)
  3) pareto_frontier_adv4px_<tag>.png   (encrypt_ms vs Entropy with Pareto lines)

Selection logic (fact-based)
----------------------------
We do *not* claim "4px is always better".
Instead, we label specific 4px rows that are objectively strong under the plotted
multi-objective criteria:

- Cost-benefit / Pareto frontier:
    objectives: minimize encrypt_ms, maximize Entropy
    selection: global Pareto-optimal set across *all* rows (3px+4px)

- Security trade-off:
    objectives: maximize Entropy, minimize Corr_H
    selection (two-part, union):
      (A) Top-K 4px rows by dominance count vs 3px (how many 3px rows they dominate)
      (B) Top-K_entropy 4px rows whose Entropy exceeds the maximum Entropy of 3px

All selected points are annotated with config labels (image_id, block_size,
key_kind, perm_kind) and dominance counts.

Usage
-----
python plot_advantage_points.py \
  --data-dir out/grid_run \
  --outdir figures \
  --tag GPT_PLUS_RawData \
  --verbose

"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd

import matplotlib

# Headless-safe
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------
# Helpers: data I/O
# ----------------------------

def _die(msg: str, code: int = 2) -> None:
    print(f"[FATAL] {msg}", file=sys.stderr)
    raise SystemExit(code)


def read_csv_or_die(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        _die(f"Missing required file: {path}")
    try:
        return pd.read_csv(path)
    except Exception as e:
        _die(f"Failed to read CSV {path}: {e}")
        raise


def merge_security_runtime(security: pd.DataFrame, runtime: pd.DataFrame) -> pd.DataFrame:
    """Row-align security/runtime by their shared experiment-design keys."""

    # These keys are present in the user's uploaded CSVs.
    keys = [
        "image_id",
        "spe_mode",
        "block_size",
        "key_kind",
        "perm_kind",
        "key_mode",
        "perm_seed_mode",
        "channel_mode",
    ]

    missing_sec = [k for k in keys if k not in security.columns]
    missing_run = [k for k in keys if k not in runtime.columns]
    if missing_sec:
        _die(f"security.csv missing required keys: {missing_sec}")
    if missing_run:
        _die(f"runtime.csv missing required keys: {missing_run}")

    merged = pd.merge(security, runtime, on=keys, how="inner")

    if len(merged) != len(security) or len(merged) != len(runtime):
        # Don't guess; be explicit.
        print(
            "[WARN] security/runtime row counts differ after merge. "
            f"security={len(security)}, runtime={len(runtime)}, merged={len(merged)}",
            file=sys.stderr,
        )

    return merged


# ----------------------------
# Helpers: Pareto / dominance
# ----------------------------

def pareto_mask(df: pd.DataFrame, x: str, y: str, *, minimize_x: bool, maximize_y: bool) -> np.ndarray:
    """Return boolean mask for Pareto-optimal points under (x,y) objectives.

    - minimize_x=True means smaller x is better.
    - maximize_y=True means larger y is better.

    A point is Pareto-optimal if no other point dominates it.
    """

    if x not in df.columns or y not in df.columns:
        _die(f"pareto_mask: missing columns {x} or {y}")

    X = df[x].to_numpy()
    Y = df[y].to_numpy()
    n = len(df)
    keep = np.ones(n, dtype=bool)

    for i in range(n):
        if not keep[i]:
            continue
        xi, yi = X[i], Y[i]

        if minimize_x and maximize_y:
            dom = (X <= xi) & (Y >= yi) & ((X < xi) | (Y > yi))
        elif minimize_x and not maximize_y:
            dom = (X <= xi) & (Y <= yi) & ((X < xi) | (Y < yi))
        elif (not minimize_x) and maximize_y:
            dom = (X >= xi) & (Y >= yi) & ((X > xi) | (Y > yi))
        else:
            dom = (X >= xi) & (Y <= yi) & ((X > xi) | (Y < yi))

        if np.any(dom):
            keep[i] = False

    return keep


def dominance_count(
    df_candidate: pd.DataFrame,
    df_ref: pd.DataFrame,
    x: str,
    y: str,
    *,
    minimize_x: bool,
    maximize_y: bool,
) -> np.ndarray:
    """For each candidate row, count how many ref rows it dominates."""

    if x not in df_candidate.columns or y not in df_candidate.columns:
        _die(f"dominance_count: candidate missing {x} or {y}")
    if x not in df_ref.columns or y not in df_ref.columns:
        _die(f"dominance_count: ref missing {x} or {y}")

    C = df_candidate[[x, y]].to_numpy()
    R = df_ref[[x, y]].to_numpy()

    out = []
    for cx, cy in C:
        if minimize_x and maximize_y:
            dom = (R[:, 0] >= cx) & (R[:, 1] <= cy) & ((R[:, 0] > cx) | (R[:, 1] < cy))
        elif minimize_x and not maximize_y:
            dom = (R[:, 0] >= cx) & (R[:, 1] >= cy) & ((R[:, 0] > cx) | (R[:, 1] > cy))
        elif (not minimize_x) and maximize_y:
            dom = (R[:, 0] <= cx) & (R[:, 1] <= cy) & ((R[:, 0] < cx) | (R[:, 1] < cy))
        else:
            dom = (R[:, 0] <= cx) & (R[:, 1] >= cy) & ((R[:, 0] < cx) | (R[:, 1] > cy))

        out.append(int(dom.sum()))

    return np.asarray(out, dtype=int)


def pareto_frontier_points(df: pd.DataFrame, x: str, y: str, *, minimize_x: bool, maximize_y: bool) -> pd.DataFrame:
    mask = pareto_mask(df, x, y, minimize_x=minimize_x, maximize_y=maximize_y)
    pts = df.loc[mask].copy()

    # Sort for nicer plotting of the frontier line.
    if minimize_x:
        pts = pts.sort_values([x, y], ascending=[True, False])
    else:
        pts = pts.sort_values([x, y], ascending=[False, False])

    return pts


# ----------------------------
# Helpers: labels / annotation
# ----------------------------

_ABBREV = {
    "logistic": "log",
    "mcml": "mcm",
    "ijcml": "ijc",
}


def _abbr(s: str) -> str:
    if not isinstance(s, str):
        return str(s)
    return _ABBREV.get(s, s)


def make_cfg_label(row: pd.Series, *, dom: int | None = None) -> str:
    """Compact label: img|bXX|k/p (+dom)"""

    img = row.get("image_id", "?")
    b = row.get("block_size", "?")
    k = _abbr(row.get("key_kind", "?"))
    p = _abbr(row.get("perm_kind", "?"))

    base = f"{img}|b{b}|{k}/{p}"
    if dom is None:
        return base
    return f"{base} (dom={dom})"


def _generate_offset_candidates():
    """Generate a list of (dx, dy) offset candidates in *points*.

    We deliberately try many directions and radii so we can place labels
    without overlapping each other or leaving the axes.
    """
    radii = [10, 14, 18, 24, 30, 38, 46, 58]
    angles_deg = [0, 45, 90, 135, 180, 225, 270, 315]
    candidates = []
    for r in radii:
        for deg in angles_deg:
            a = np.deg2rad(deg)
            candidates.append((float(r * np.cos(a)), float(r * np.sin(a))))
    # A few extra long offsets for very dense clusters
    candidates.extend([(0.0, 70.0), (0.0, -70.0), (70.0, 0.0), (-70.0, 0.0)])
    return candidates


def _bbox_overlaps_any(bbox, others):
    for b in others:
        if bbox.overlaps(b):
            return True
    return False


def annotate_points(ax, df_points, label_style='short'):
    """Annotate selected points with collision-aware placement.

    The original fixed-offset labeling caused many overlaps. Here we try a set
    of candidate offsets (in points) and keep the first placement that:
      1) stays inside the axes panel, and
      2) does not overlap previously placed label boxes.

    Notes
    -----
    * This function intentionally labels only the selected points (e.g., the
      highlighted 4px advantage set) to avoid clutter.
    * If the plot is extremely dense, some overlap may still occur, but this
      approach reduces it substantially without extra dependencies.
    """
    if df_points is None or len(df_points) == 0:
        return

    fig = ax.figure
    # Ensure we have a renderer so we can measure text bounding boxes.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bbox = ax.get_window_extent(renderer=renderer)

    placed_bboxes = []
    candidates = _generate_offset_candidates()

    def make_label(row):
        if label_style == 'short':
            img = str(row.get('image_id', 'img'))
            bs = str(row.get('block_size', 'b'))
            kk = str(row.get('key_kind', 'k'))
            pk = str(row.get('perm_kind', 'p'))
            return f"{img}|b{bs}|{kk}/{pk} (dom={row.get('dom', '?')})"
        # fallback
        return str(row.get('label', ''))

    # Plot higher-dominance points first so the most important labels get the best positions.
    df_plot = df_points.copy()
    if 'dom' in df_plot.columns:
        df_plot = df_plot.sort_values('dom', ascending=False)

    for _, row in df_plot.iterrows():
        x, y = float(row['encrypt_ms']), float(row['Entropy'])
        label = make_label(row)

        best_ann = None
        best_bbox = None

        for dx, dy in candidates:
            ann = ax.annotate(
                label,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords='offset points',
                fontsize=8,
                ha='left' if dx >= 0 else 'right',
                va='bottom' if dy >= 0 else 'top',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='0.4', alpha=0.75, lw=0.6),
                arrowprops=dict(arrowstyle='-', color='0.35', lw=0.7, alpha=0.8),
                annotation_clip=True,
                zorder=5,
            )

            # Need a draw to materialize the text extent.
            fig.canvas.draw()
            bbox = ann.get_window_extent(renderer=renderer).expanded(1.02, 1.10)

            # 1) Keep label inside the axes panel.
            inside = (bbox.x0 >= ax_bbox.x0) and (bbox.y0 >= ax_bbox.y0) and (bbox.x1 <= ax_bbox.x1) and (bbox.y1 <= ax_bbox.y1)

            # 2) Avoid overlap with already placed labels.
            ok = inside and (not _bbox_overlaps_any(bbox, placed_bboxes))

            if ok:
                best_ann = ann
                best_bbox = bbox
                break

            ann.remove()

        if best_ann is None:
            # Fallback: keep the last placement even if it overlaps.
            dx, dy = candidates[-1]
            best_ann = ax.annotate(
                label,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords='offset points',
                fontsize=8,
                ha='left' if dx >= 0 else 'right',
                va='bottom' if dy >= 0 else 'top',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='0.4', alpha=0.75, lw=0.6),
                arrowprops=dict(arrowstyle='-', color='0.35', lw=0.7, alpha=0.8),
                annotation_clip=True,
                zorder=5,
            )
            fig.canvas.draw()
            best_bbox = best_ann.get_window_extent(renderer=renderer).expanded(1.02, 1.10)

        placed_bboxes.append(best_bbox)





# ----------------------------
# Plot builders
# ----------------------------

def plot_cost_benefit(merged: pd.DataFrame, df_sel: pd.DataFrame, outpath: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 8))

    d3 = merged[merged["spe_mode"] == "3px"]
    d4 = merged[merged["spe_mode"] == "4px"]

    ax.scatter(d3["encrypt_ms"], d3["Entropy"], marker="o", alpha=0.7, label="3px")
    ax.scatter(d4["encrypt_ms"], d4["Entropy"], marker="x", alpha=0.7, label="4px")

    # Highlight selected points
    if not df_sel.empty:
        ax.scatter(
            df_sel["encrypt_ms"],
            df_sel["Entropy"],
            marker="x",
            s=120,
            linewidths=2.0,
            label="4px highlighted",
        )

    ax.set_title("(B) Cost-Benefit: Encryption Time vs Entropy (Row-aligned) [4px highlights]")
    ax.set_xlabel("Encryption Time (ms) - left is faster")
    ax.set_ylabel("Entropy - higher is better")

    # Keep consistent with existing figures
    # Place the text near the top-left corner of data range
    x_min, x_max = merged["encrypt_ms"].min(), merged["encrypt_ms"].max()
    y_min, y_max = merged["Entropy"].min(), merged["Entropy"].max()
    ax.text(
        x_min + 0.02 * (x_max - x_min),
        y_max - 0.05 * (y_max - y_min),
        "Ideal Zone\n(Fast & Secure)",
        fontsize=12,
        fontweight="bold",
    )

    if not df_sel.empty:
        annotate_points(ax, df_sel, "encrypt_ms", "Entropy", "_label")

    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def plot_security_tradeoff(security: pd.DataFrame, df_sel: pd.DataFrame, outpath: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 8))

    d3 = security[security["spe_mode"] == "3px"]
    d4 = security[security["spe_mode"] == "4px"]

    ax.scatter(d3["Entropy"], d3["Corr_H"], marker="o", alpha=0.7, label="3px")
    ax.scatter(d4["Entropy"], d4["Corr_H"], marker="x", alpha=0.7, label="4px")

    if not df_sel.empty:
        ax.scatter(
            df_sel["Entropy"],
            df_sel["Corr_H"],
            marker="x",
            s=120,
            linewidths=2.0,
            label="4px highlighted",
        )

    ax.set_title("(D) Security Trade-off: Entropy vs Horizontal Correlation [4px highlights]")
    ax.set_xlabel("Entropy (higher is better)")
    ax.set_ylabel("Horizontal Correlation (lower is better)")

    # Follow the original plot convention (lower correlation drawn higher)
    ax.invert_yaxis()

    x_min, x_max = security["Entropy"].min(), security["Entropy"].max()
    y_min, y_max = security["Corr_H"].min(), security["Corr_H"].max()

    ax.text(
        x_max - 0.25 * (x_max - x_min),
        y_min + 0.08 * (y_max - y_min),
        "Ideal Zone\n(High Entropy & Low Corr)",
        fontsize=16,
        fontweight="bold",
    )

    if not df_sel.empty:
        annotate_points(ax, df_sel, "Entropy", "Corr_H", "_label")

    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def plot_pareto_frontier(merged: pd.DataFrame, outpath: str, df_sel: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 8))

    d3 = merged[merged["spe_mode"] == "3px"]
    d4 = merged[merged["spe_mode"] == "4px"]

    ax.scatter(d3["encrypt_ms"], d3["Entropy"], marker="o", alpha=0.7, label="3px")
    ax.scatter(d4["encrypt_ms"], d4["Entropy"], marker="x", alpha=0.7, label="4px")

    # Pareto front per mode (same as the original paper figures)
    f3 = pareto_frontier_points(d3, "encrypt_ms", "Entropy", minimize_x=True, maximize_y=True)
    f4 = pareto_frontier_points(d4, "encrypt_ms", "Entropy", minimize_x=True, maximize_y=True)

    ax.plot(f3["encrypt_ms"], f3["Entropy"], linestyle="-", linewidth=2, label="3px Pareto frontier")
    ax.plot(f4["encrypt_ms"], f4["Entropy"], linestyle="-", linewidth=2, label="4px Pareto frontier")

    # Highlight global-front 4px points
    if not df_sel.empty:
        ax.scatter(
            df_sel["encrypt_ms"],
            df_sel["Entropy"],
            marker="x",
            s=140,
            linewidths=2.3,
            label="4px highlighted",
        )
        annotate_points(ax, df_sel, "encrypt_ms", "Entropy", "_label")

    ax.set_title("Pareto Frontier: Encryption Time vs Entropy (lower time, higher entropy) [4px highlights]")
    ax.set_xlabel("encrypt_ms (lower is better)")
    ax.set_ylabel("Entropy (higher is better)")
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


# ----------------------------
# Main: selection + plotting
# ----------------------------

def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="out/grid_run", help="Directory containing security.csv and runtime.csv")
    ap.add_argument("--outdir", default="figures", help="Output directory for annotated figures")
    ap.add_argument("--tag", default="GPT_PLUS_RawData", help="Filename suffix tag")

    # Selection sizes for security-tradeoff highlights.
    ap.add_argument("--tradeoff-k-dom", type=int, default=4, help="Top-K 4px points by dominance count (trade-off plot)")
    ap.add_argument(
        "--tradeoff-k-entropy",
        type=int,
        default=2,
        help="Top-K 4px points whose Entropy exceeds max(3px) (trade-off plot)",
    )

    ap.add_argument("-v", "--verbose", action="count", default=0)

    args = ap.parse_args(argv)

    os.makedirs(args.outdir, exist_ok=True)

    security_path = os.path.join(args.data_dir, "security.csv")
    runtime_path = os.path.join(args.data_dir, "runtime.csv")

    security = read_csv_or_die(security_path)
    runtime = read_csv_or_die(runtime_path)

    # Sanity checks: required columns
    for col in ["Entropy", "Corr_H"]:
        if col not in security.columns:
            _die(f"security.csv missing required column: {col}")
    for col in ["encrypt_ms"]:
        if col not in runtime.columns:
            _die(f"runtime.csv missing required column: {col}")

    merged = merge_security_runtime(security, runtime)

    # ----------------------------
    # (1) Cost-benefit / Pareto: select global Pareto-optimal points
    # ----------------------------
    mask_global_cb = pareto_mask(merged, "encrypt_ms", "Entropy", minimize_x=True, maximize_y=True)
    global_front = merged.loc[mask_global_cb].copy()

    # Keep only 4px points for highlight (user request)
    global_front_4px = global_front[global_front["spe_mode"] == "4px"].copy()

    # Dominance count vs 3px for reporting
    m3 = merged[merged["spe_mode"] == "3px"]
    m4 = merged[merged["spe_mode"] == "4px"]

    dom4_cb = dominance_count(m4, m3, "encrypt_ms", "Entropy", minimize_x=True, maximize_y=True)
    m4 = m4.copy()
    m4["dom3_count_cb"] = dom4_cb

    # Attach dom count to highlighted subset
    key_cols = [
        "image_id",
        "spe_mode",
        "block_size",
        "key_kind",
        "perm_kind",
        "key_mode",
        "perm_seed_mode",
        "channel_mode",
    ]

    global_front_4px = pd.merge(
        global_front_4px,
        m4[key_cols + ["dom3_count_cb"]],
        on=key_cols,
        how="left",
        validate="1:1",
    )

    global_front_4px["_label"] = global_front_4px.apply(
        lambda r: make_cfg_label(r, dom=int(r["dom3_count_cb"]) if pd.notna(r["dom3_count_cb"]) else None),
        axis=1,
    )

    # ----------------------------
    # (2) Security trade-off: pick dominance-heavy + entropy-ceiling points
    # ----------------------------
    s3 = security[security["spe_mode"] == "3px"]
    s4 = security[security["spe_mode"] == "4px"].copy()

    dom4_trade = dominance_count(s4, s3, "Corr_H", "Entropy", minimize_x=True, maximize_y=True)
    s4["dom3_count_trade"] = dom4_trade

    # (A) Top-K by dominance count
    sel_dom = s4.sort_values(["dom3_count_trade", "Entropy"], ascending=[False, False]).head(args.tradeoff_k_dom)

    # (B) Top-K where entropy exceeds max 3px
    max_entropy_3px = float(s3["Entropy"].max())
    sel_entropy = s4[s4["Entropy"] > max_entropy_3px].sort_values("Entropy", ascending=False).head(args.tradeoff_k_entropy)

    sel_trade = pd.concat([sel_dom, sel_entropy], ignore_index=True)
    sel_trade = sel_trade.drop_duplicates(subset=key_cols)

    sel_trade["_label"] = sel_trade.apply(lambda r: make_cfg_label(r, dom=int(r["dom3_count_trade"])), axis=1)

    # ----------------------------
    # Reporting
    # ----------------------------
    if args.verbose:
        print("\n=== 4px advantage highlights (fact-based selection) ===\n")

        if global_front_4px.empty:
            print("[Cost-benefit] Global Pareto front contains no 4px points (unexpected for the provided dataset).")
        else:
            cols = ["image_id", "block_size", "key_kind", "perm_kind", "encrypt_ms", "Entropy", "dom3_count_cb"]
            print("[Cost-benefit / Pareto] 4px points on *global* Pareto front (min encrypt_ms, max Entropy):")
            print(global_front_4px[cols].sort_values(["encrypt_ms", "Entropy"], ascending=[True, False]).to_string(index=False))
            print()

        cols_t = ["image_id", "block_size", "key_kind", "perm_kind", "Entropy", "Corr_H", "dom3_count_trade"]
        print(
            "[Security trade-off] Selected 4px points (Top dominance + Entropy ceiling vs 3px):\n"
            f"  - max Entropy among 3px = {max_entropy_3px:.6f}"  # derived from dataset
        )
        print(sel_trade[cols_t].to_string(index=False))
        print()

    # Save selections for reproducibility
    sel_dir = os.path.join(args.outdir, "_adv_selections")
    os.makedirs(sel_dir, exist_ok=True)

    global_front_4px.to_csv(os.path.join(sel_dir, f"global_pareto_4px_{args.tag}.csv"), index=False)
    sel_trade.to_csv(os.path.join(sel_dir, f"tradeoff_highlights_4px_{args.tag}.csv"), index=False)

    # ----------------------------
    # Plotting
    # ----------------------------
    out_cost = os.path.join(args.outdir, f"cost_benefit_adv4px_{args.tag}.png")
    out_trade = os.path.join(args.outdir, f"security_tradeoff_adv4px_{args.tag}.png")
    out_pareto = os.path.join(args.outdir, f"pareto_frontier_adv4px_{args.tag}.png")

    plot_cost_benefit(merged, global_front_4px, out_cost)
    plot_security_tradeoff(security, sel_trade, out_trade)
    plot_pareto_frontier(merged, out_pareto, global_front_4px)

    if args.verbose:
        print("Saved:")
        print(f"  - {out_cost}")
        print(f"  - {out_trade}")
        print(f"  - {out_pareto}")
        print(f"  - selections in {sel_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
