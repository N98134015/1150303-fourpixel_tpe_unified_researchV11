#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""experiments/_legacy/plot_paper_style_figures.py (fixed)

本檔案是針對您提供的 legacy 畫圖腳本進行「可重現且可讀」的修正版。

本版重點修正（依據您回報的兩個問題）
-------------------------------------
(1) 12 條曲線的顏色/線型辨識度不足
    - 明確指定 12 色高對比 palette + 12 種 marker。
    - 同一個 method label 在不同圖中保持一致配色。

(2) --annotate-lines / legend 排版問題
    - 既有版本的 inline annotation 直接畫在最後一個資料點上：
      當多條曲線在末端幾乎重疊（例如 disruption_ssim、thumbnail_ssim）時，
      文字會互相覆蓋，肉眼看起來就像「只剩一個 label」。
    - 既有版本生成 security_{Entropy,Corr_H,Corr_V,Corr_D}.png 時，
      沒有把 CLI 的 --annotate-lines / legend 設定傳入 plot_curves()
      (因此會固定使用預設 legend_outside=True 且不做標註)。

    本版改成：
    - 提供 legend 位置選項：inside / bottom / right / none
    - direct-label（原 --annotate-lines）改用「右側對齊 + 避免重疊」的
      direct labeling：
        * 在 x_max 右側留白
        * 依 y_end 排序，讓 label 垂直分散
        * 用細線連回真實的端點
      這樣即使 12 條線最後都聚在一起，也能看清楚每一條線對應的 method。

使用方式（建議）
----------------
# 產圖（legend 放底部、並在右側 direct label）
python plot_paper_style_figures_fixed.py \
  --in-dir out/grid_run --out-dir out/grid_run/fig_robust \
  --annotate-lines --legend bottom --label-style short --verbose

注意：
- --annotate-lines 會啟用 direct labeling（右側分散標註），並自動擴張 xlim。
- label-style=short 會把 logistic/ijcml 縮寫成 log/ij，降低版面壓力。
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
    return {str(c).strip().lower(): str(c) for c in df.columns}


def find_col(df: pd.DataFrame, *candidates: str) -> Optional[str]:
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
    if raw.empty:
        return pd.DataFrame()

    gcols = [c for c in group_cols if c in raw.columns]
    if not gcols:
        if verbose:
            print(f"[warn] cannot aggregate: none of group cols exist. need one of {list(group_cols)}")
        return pd.DataFrame()

    num_cols = raw.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        if verbose:
            print("[warn] cannot aggregate: no numeric columns found.")
        return pd.DataFrame()

    out = raw.groupby(gcols, dropna=False)[num_cols].mean().reset_index()
    if verbose:
        print(f"[ok] aggregated mean from raw: grouped_by={gcols} -> shape={out.shape}")
    return out


def load_mean_or_raw(in_dir: Path, stem: str, group_cols: Sequence[str], verbose: bool = False) -> Tuple[pd.DataFrame, str]:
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
# Plot styling (12-line friendly)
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

_STYLE_MAP: Dict[str, Dict[str, str]] = {}


_ABBR = {
    "logistic": "log",
    "ijcml": "ij",
    "mcml": "mcml",
    "cml": "cml",
    "chacha20": "c20",
    "none": "none",
}


def _abbr_token(x: str) -> str:
    s = str(x).strip()
    key = s.lower()
    return _ABBR.get(key, s)


def _label_transform(label: str, style: str) -> str:
    """Transform label into short/long form.

    label is typically "spe_mode/key_kind/perm_kind".
    """
    if style == "full":
        return label

    parts = [p.strip() for p in str(label).split("/")]
    # Apply abbreviation token-wise.
    parts2 = [_abbr_token(p) for p in parts]
    return "/".join(parts2)


def _ensure_style_for_labels(labels: Sequence[str]) -> None:
    """Assign deterministic (color, marker) for any unseen label."""
    global _STYLE_MAP
    for lab in sorted(set(labels)):
        if lab in _STYLE_MAP:
            continue
        idx = len(_STYLE_MAP)
        _STYLE_MAP[lab] = {
            "color": _PALETTE_12[idx % len(_PALETTE_12)],
            "marker": _MARKERS_12[idx % len(_MARKERS_12)],
            "linestyle": "-",
        }


# -----------------------------
# Direct labeling (avoid overlap)
# -----------------------------

def _direct_label_right(
    ax: plt.Axes,
    endpoints: List[Dict[str, float | str]],
    *,
    label_fontsize: int = 7,
    connector_lw: float = 0.8,
    x_pad_ratio: float = 0.03,
    y_pad_ratio: float = 0.02,
) -> None:
    """Place non-overlapping labels on the right side.

    endpoints: list of dict with keys:
      - x_end (float)
      - y_end (float)
      - text (str)
      - color (str)

    Strategy:
    - Put all labels at x_text = x_max + pad.
    - Sort by y_end, then spread vertically with minimum separation.
    - If labels go out of y-range, shift back inside.
    - Draw a thin connector from the true end point to the label.
    """
    if not endpoints:
        return

    # Make sure axis limits exist.
    ax.relim()
    ax.autoscale_view()

    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x_range = x1 - x0
    y_range = y1 - y0
    if x_range == 0:
        x_range = 1.0
    if y_range == 0:
        y_range = 1.0

    # Expand y-limits slightly (gives more room to spread labels without touching borders)
    y_pad = y_range * float(y_pad_ratio)
    y0e, y1e = y0 - y_pad, y1 + y_pad
    ax.set_ylim(y0e, y1e)

    # Re-read after expansion
    y0, y1 = ax.get_ylim()
    y_range = y1 - y0

    x_pad = x_range * float(x_pad_ratio)
    x_text = x1 + x_pad
    x_right = x_text + x_pad * 2
    ax.set_xlim(x0, x_right)

    # Sort endpoints by y (bottom to top)
    items = sorted(endpoints, key=lambda d: float(d["y_end"]))

    # Minimum separation so that 12 labels can be distinguished.
    dy_min = y_range / (len(items) + 2)

    y_texts: List[float] = []
    for it in items:
        y = float(it["y_end"])  # initial
        if y_texts:
            y = max(y, y_texts[-1] + dy_min)
        y_texts.append(y)

    # If we overflow top, shift all down.
    overflow = y_texts[-1] - y1
    if overflow > 0:
        y_texts = [y - overflow for y in y_texts]

    # If we underflow bottom, shift all up.
    under = y0 - y_texts[0]
    if under > 0:
        y_texts = [y + under for y in y_texts]

    # Draw
    for it, y_t in zip(items, y_texts):
        x_e = float(it["x_end"])
        y_e = float(it["y_end"])
        txt = str(it["text"])
        col = str(it["color"])

        # connector
        ax.plot([x_e, x_text], [y_e, y_t], color=col, linewidth=connector_lw, alpha=0.7)
        ax.text(x_text, y_t, txt, color=col, fontsize=label_fontsize, va="center", ha="left")


# -----------------------------
# Main plotting
# -----------------------------

def plot_curves(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    out_path: Path,
    title: str,
    y_label: str,
    group_cols: Sequence[str] = ("spe_mode", "key_kind", "perm_kind"),
    *,
    verbose: bool = False,
    legend: str = "bottom",
    label_style: str = "short",
    annotate_lines: bool = False,
) -> bool:
    """Grouped curve plot.

    Parameters
    ----------
    legend : {'inside','bottom','right','none'}
    label_style : {'short','full'}
    annotate_lines : bool
        啟用 direct labeling（右側分散標註），避免線尾重疊時看不到 label。
    """
    if df.empty:
        if verbose:
            print(f"[skip] {out_path.name}: dataframe empty")
        return False

    if legend not in {"inside", "bottom", "right", "none"}:
        raise ValueError(f"legend must be one of inside/bottom/right/none, got {legend}")
    if label_style not in {"short", "full"}:
        raise ValueError(f"label_style must be short/full, got {label_style}")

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

    # Collect groups
    groups: List[Tuple[str, pd.DataFrame]] = []
    for gvals, sub in df_plot.groupby(real_group_cols, dropna=False):
        if not isinstance(gvals, tuple):
            gvals = (gvals,)
        label_full = "/".join(str(v) for v in gvals)
        label = _label_transform(label_full, label_style)
        groups.append((label, sub))

    if not groups:
        if verbose:
            print(f"[skip] {out_path.name}: no groups after grouping by {real_group_cols}")
        return False

    labels = [lab for lab, _ in groups]
    _ensure_style_for_labels(labels)

    # Stable draw order
    groups.sort(key=lambda t: t[0])

    fig = plt.figure(figsize=(9, 5))
    ax = plt.gca()

    endpoints: List[Dict[str, float | str]] = []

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

        # Store endpoint for direct labeling
        try:
            x_last = float(sub[x_real].iloc[-1])
            y_last = float(sub[y_real].iloc[-1])
            endpoints.append({"x_end": x_last, "y_end": y_last, "text": label, "color": st["color"]})
        except Exception:
            pass

    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)

    # Direct labels (right side) — recommended when curves overlap.
    if annotate_lines:
        _direct_label_right(ax, endpoints)

    # Legend placement
    if legend == "none":
        pass
    elif legend == "inside":
        ax.legend(fontsize=8, ncol=2, loc="best", frameon=True)
    elif legend == "right":
        ax.legend(fontsize=8, ncol=1, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, frameon=True)
        plt.tight_layout(rect=[0, 0, 0.78, 1])
    elif legend == "bottom":
        # Put legend below the plot to avoid wasting horizontal space.
        ax.legend(
            fontsize=8,
            ncol=3,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            frameon=True,
        )
        plt.tight_layout(rect=[0, 0.05, 1, 1])

    if legend in {"none", "inside"}:
        plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

    if verbose:
        print(f"[save] {out_path}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="Directory containing *_mean.csv (or raw *.csv).")
    ap.add_argument("--out-dir", required=True, help="Directory to write figures.")
    ap.add_argument("--verbose", action="store_true", help="Print detailed diagnostics.")

    # Backward compatible flag name
    ap.add_argument(
        "--annotate-lines",
        action="store_true",
        help="在每條曲線右側做 direct labeling（避免末端重疊導致看不到 label）",
    )

    ap.add_argument(
        "--legend",
        choices=["inside", "bottom", "right", "none"],
        default="bottom",
        help="legend 位置（預設 bottom；不再預設 right 以免浪費空白）",
    )

    ap.add_argument(
        "--label-style",
        choices=["short", "full"],
        default="short",
        help="曲線 label 顯示風格：short(例: 4px/log/ij) 或 full(例: 4px/logistic/ijcml)",
    )

    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    verbose = bool(args.verbose)

    if verbose:
        print("== plot_paper_style_figures (fixed) ==")
        print(f"in_dir : {in_dir}")
        print(f"out_dir: {out_dir}")

    # Mean tables in this project are grouped by these columns.
    group_cols = ("spe_mode", "block_size", "key_kind", "perm_kind")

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

    legend = str(args.legend)
    label_style = str(args.label_style)
    annotate = bool(args.annotate_lines)

    # Runtime
    plot_curves(
        df_runtime,
        "block_size",
        "encrypt_ms",
        out_dir / "runtime_encrypt_ms.png",
        "Encrypt Time",
        "encrypt_ms",
        verbose=verbose,
        legend=legend,
        label_style=label_style,
        annotate_lines=annotate,
    )
    plot_curves(
        df_runtime,
        "block_size",
        "decrypt_ms",
        out_dir / "runtime_decrypt_ms.png",
        "Decrypt Time",
        "decrypt_ms",
        verbose=verbose,
        legend=legend,
        label_style=label_style,
        annotate_lines=annotate,
    )

    # CPA/security-like metrics inside CPA table (project-dependent)
    for y in [
        "Entropy",
        "Corr_H",
        "Corr_V",
        "Corr_D",
        "hist_chi_square",
        "hist_chi_pvalue",
    ]:
        out_path = out_dir / f"cpa_{y}.png"
        plot_curves(
            df_cpa,
            "block_size",
            y,
            out_path,
            f"CPA: {y}",
            y,
            verbose=verbose,
            legend=legend,
            label_style=label_style,
            annotate_lines=annotate,
        )

    # Key sensitivity
    for y in ["keysens_npcr", "keysens_uaci"]:
        out_path = out_dir / f"keysens_{y}.png"
        plot_curves(
            df_keysens,
            "block_size",
            y,
            out_path,
            f"KeySens: {y}",
            y,
            verbose=verbose,
            legend=legend,
            label_style=label_style,
            annotate_lines=annotate,
        )

    # Disruption SSIM (may be in security / thumbnail / cpa table depending on pipeline)
    disrupt_col_sec = find_col(df_security, "disrupt_ssim")
    disrupt_col_th = find_col(df_thumb, "disrupt_ssim")
    disrupt_col_cpa = find_col(df_cpa, "disrupt_ssim")

    if disrupt_col_sec is not None:
        plot_curves(
            df_security,
            "block_size",
            "disrupt_ssim",
            out_dir / "disrupt_ssim.png",
            "Disruption SSIM",
            "SSIM",
            verbose=verbose,
            legend=legend,
            label_style=label_style,
            annotate_lines=annotate,
        )
    elif disrupt_col_th is not None:
        plot_curves(
            df_thumb,
            "block_size",
            "disrupt_ssim",
            out_dir / "disrupt_ssim.png",
            "Disruption SSIM",
            "SSIM",
            verbose=verbose,
            legend=legend,
            label_style=label_style,
            annotate_lines=annotate,
        )
    elif disrupt_col_cpa is not None:
        plot_curves(
            df_cpa,
            "block_size",
            "disrupt_ssim",
            out_dir / "disrupt_ssim.png",
            "Disruption SSIM",
            "SSIM",
            verbose=verbose,
            legend=legend,
            label_style=label_style,
            annotate_lines=annotate,
        )
    else:
        if verbose:
            print("[skip] disrupt_ssim.png: column disrupt_ssim not found in security/thumbnail/cpa")

    # Security (Entropy + correlations)
    for y in ["Entropy", "Corr_H", "Corr_V", "Corr_D"]:
        out_path = out_dir / f"security_{y}.png"
        plot_curves(
            df_security,
            "block_size",
            y,
            out_path,
            f"Security: {y}",
            y,
            verbose=verbose,
            legend=legend,
            label_style=label_style,
            annotate_lines=annotate,
        )

    # Thumbnail SSIM (leakage proxy: plaintext thumbnail vs cipher-preview thumbnail)
    # NOTE: This is NOT a decryption-fidelity metric.
    if (not df_thumb.empty) and ("thumb_ssim" in df_thumb.columns):
        plot_curves(
            df_thumb,
            "block_size",
            "thumb_ssim",
            out_dir / "thumbnail_thumb_ssim.png",
            "Thumbnail SSIM (plain thumbnail vs cipher-preview thumbnail)",
            "SSIM (higher = more leakage)",
            verbose=verbose,
            legend=legend,
            label_style=label_style,
            annotate_lines=annotate,
        )

    # Thumbnail SSIM in raw-cipher domain (sanity check for block-sum preservation)
    if (not df_thumb.empty) and ("thumb_ssim_raw" in df_thumb.columns):
        plot_curves(
            df_thumb,
            "block_size",
            "thumb_ssim_raw",
            out_dir / "thumbnail_thumb_ssim_rawcipher.png",
            "Thumbnail SSIM (plain thumbnail vs raw-cipher thumbnail)",
            "SSIM",
            verbose=verbose,
            legend=legend,
            label_style=label_style,
            annotate_lines=annotate,
        )

    # Round-trip SSIM (plaintext vs decrypted plaintext) — correct lossless reconstruction check
    if (not df_thumb.empty) and ("rt_ssim" in df_thumb.columns):
        plot_curves(
            df_thumb,
            "block_size",
            "rt_ssim",
            out_dir / "roundtrip_ssim.png",
            "Round-trip SSIM (original vs decrypted)",
            "SSIM",
            verbose=verbose,
            legend=legend,
            label_style=label_style,
            annotate_lines=annotate,
        )

    # Round-trip exact match rate (mean over images; 1.0 means lossless for all images)
    if (not df_thumb.empty) and ("rt_exact_match" in df_thumb.columns):
        plot_curves(
            df_thumb,
            "block_size",
            "rt_exact_match",
            out_dir / "roundtrip_exact_match.png",
            "Round-trip exact match rate (original vs decrypted)",
            "Exact match rate",
            verbose=verbose,
            legend=legend,
            label_style=label_style,
            annotate_lines=annotate,
        )


    # CPA diffusion metrics (V5 legacy): NPCR/UACI under CPA
    # These 4 plots used to exist in V5 but were accidentally omitted in V9.
    for y in [
        "cpa_npcr_diff",
        "cpa_npcr_global",
        "cpa_uaci_diff",
        "cpa_uaci_global",
    ]:
        out_path = out_dir / f"cpa_{y}.png"
        plot_curves(
            df_cpa,
            "block_size",
            y,
            out_path,
            f"CPA metric {y} vs block_size",
            y,
            verbose=verbose,
            legend=legend,
            label_style=label_style,
            annotate_lines=annotate,
        )

    if verbose:
        print("\n[done] figure generation completed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
