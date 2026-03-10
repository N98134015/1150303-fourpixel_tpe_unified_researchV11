#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reproduce_proof_figures_plus.py

A research-grade, reproducible analysis pipeline for the "Four-Pixel Sum-Preserving Encryption"
evaluation suite.

This script is designed to supersede lightweight plotting scripts by providing:

1) Robust data ingestion:
   - Prefer row-level CSVs (security.csv, runtime.csv, keysens.csv, robustness.csv) when present.
   - Gracefully fall back to aggregated mean CSVs (*_mean.csv) when raw CSVs are unavailable.
   - Automatic column canonicalization (case-insensitive) with explicit ambiguity checks.

2) Correct cost-benefit alignment:
   - Attempts to merge security and runtime on the *true shared keys* (e.g., image_id, mode, key_kind, perm_kind, block_size).
   - Emits merge diagnostics (row counts, join keys, unmatched rates).
   - Only uses mode-level proxies when a proper merge is impossible (and annotates the figure/report).

3) Verification-grade statistics:
   - Descriptive statistics by spe_mode (n, mean, median, std, min, max, IQR).
   - Effect sizes (Cohen's d, Cliff's delta).
   - Two-sample tests (Welch t-test and Mann–Whitney U) + Holm correction.
   - Bootstrap confidence intervals for between-mode deltas.
   - Robustness metrics (AUC, slope, drop) computed per disturbance and optionally per key_kind.

4) Publication-quality figures (PNG/PDF):
   - comprehensive_4px_proof[_TAG].(png|pdf)
   - multimedia_security_analysis[_TAG].(png|pdf)
   - proof_of_4px_superiority[_TAG].(png|pdf)
   - pareto_frontier[_TAG].(png|pdf)   (optional extra)

5) Reproducible outputs:
   - analysis_report[_TAG].md  (human-readable)
   - analysis_results[_TAG].json (machine-readable)
   - analysis_tables/ (CSV summaries)

--------------------------------------------------------------------------------
Usage examples
--------------------------------------------------------------------------------

# (A) Run from a directory containing CSVs (recommended: raw CSVs)
python reproduce_proof_figures_plus.py --data-dir ./data --outdir ./out --tag GPT_PLUS

# (B) Force mean tables (if you only have *_mean.csv)
python reproduce_proof_figures_plus.py --data-dir ./data --prefer-raw 0 --outdir ./out

# (C) Only generate figures (skip report)
python reproduce_proof_figures_plus.py --data-dir ./data --outdir ./out --no-report

# (D) Validate inputs without plotting (CI-friendly)
python reproduce_proof_figures_plus.py --data-dir ./data --validate-only

--------------------------------------------------------------------------------
Notes
--------------------------------------------------------------------------------
- The script never fabricates data. If required columns are missing, it fails fast with
  actionable error messages.
- Theoretical ideal NPCR for 8-bit images is (1 - 1/256)*100 = 99.609375%.
  This value can be overridden via --ideal-npcr.

"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Headless-safe backend (useful on servers / CI)
import matplotlib
matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from scipy import stats  # noqa: E402

# Optional dependency (used for nicer statistical plots).
#
# IMPORTANT (compatibility):
# Some older seaborn versions (e.g., 0.11.x) are incompatible with newer pandas versions
# due to removed pandas options (e.g., 'mode.use_inf_as_null'). This script therefore
# performs a compatibility probe and will *disable seaborn* if the installed combination
# is known to break at runtime.
try:
    import seaborn as sns  # type: ignore
    _HAS_SEABORN = True
    try:
        # seaborn<=0.11 uses this option internally in some plotting functions
        pd.get_option("mode.use_inf_as_null")
    except Exception:
        _HAS_SEABORN = False
        sns = None  # type: ignore
except Exception:
    sns = None  # type: ignore
    _HAS_SEABORN = False


# ------------------------------------------------------------
# Annotation helpers (non-overlapping labels)
# ------------------------------------------------------------


def _generate_offset_candidates() -> List[Tuple[float, float]]:
    # Offsets are in points because we use 'textcoords=offset points'.
    angles = np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315])
    radii = [12, 18, 26, 34, 44, 56]
    candidates: List[Tuple[float, float]] = []
    for r in radii:
        for a in angles:
            candidates.append((float(r * np.cos(a)), float(r * np.sin(a))))
    # Fallback larger pushes
    candidates.extend([(0.0, 70.0), (0.0, -70.0), (70.0, 0.0), (-70.0, 0.0)])
    return candidates


def _bbox_within(bbox, container, pad: float = 2.0) -> bool:
    return (
        (bbox.x0 >= container.x0 + pad)
        and (bbox.x1 <= container.x1 - pad)
        and (bbox.y0 >= container.y0 + pad)
        and (bbox.y1 <= container.y1 - pad)
    )


def smart_annotate(
    ax,
    points: Sequence[Tuple[float, float, str]],
    *,
    fontsize: int = 8,
    candidates: Optional[Sequence[Tuple[float, float]]] = None,
    bbox_kwargs: Optional[Dict[str, Any]] = None,
    arrow_kwargs: Optional[Dict[str, Any]] = None,
    zorder: int = 10,
) -> None:
    'Place annotation labels with collision-avoidance (no external deps like adjustText).'

    fig = ax.figure
    try:
        fig.canvas.draw()  # ensure renderer exists
        renderer = fig.canvas.get_renderer()
    except Exception:
        renderer = None

    if candidates is None:
        candidates = _generate_offset_candidates()

    if bbox_kwargs is None:
        bbox_kwargs = dict(boxstyle="round,pad=0.2", fc="white", ec="0.3", alpha=0.75, lw=0.6)

    if arrow_kwargs is None:
        arrow_kwargs = dict(arrowstyle="-", color="0.25", lw=0.8, alpha=0.8, shrinkA=0, shrinkB=0)

    placed = []
    ax_bbox = ax.get_window_extent(renderer=renderer) if renderer is not None else None

    for x, y, label in points:
        if label is None or label == "":
            continue
        if x is None or y is None:
            continue
        if not (np.isfinite(x) and np.isfinite(y)):
            continue

        placed_ok = False
        for dx, dy in candidates:
            ann = ax.annotate(
                label,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=fontsize,
                bbox=bbox_kwargs,
                arrowprops=arrow_kwargs,
                annotation_clip=True,
                zorder=zorder,
            )

            if renderer is not None:
                fig.canvas.draw()
                bbox = ann.get_window_extent(renderer=renderer).expanded(1.02, 1.12)

                if ax_bbox is not None and (not _bbox_within(bbox, ax_bbox, pad=2.0)):
                    ann.remove()
                    continue

                if any(bbox.overlaps(b) for b in placed):
                    ann.remove()
                    continue

                placed.append(bbox)
                placed_ok = True
                break

            # If we have no renderer, keep first placement.
            placed_ok = True
            break

        if not placed_ok:
            # Fall back to last candidate.
            dx, dy = candidates[-1]
            ann = ax.annotate(
                label,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=fontsize,
                bbox=bbox_kwargs,
                arrowprops=arrow_kwargs,
                annotation_clip=True,
                zorder=zorder,
            )
            if renderer is not None:
                fig.canvas.draw()
                placed.append(ann.get_window_extent(renderer=renderer).expanded(1.02, 1.12))


def make_cfg_label(row: pd.Series) -> str:
    # Compact, human-readable label. Only uses columns that actually exist.
    img = row.get("image_id", "")
    if isinstance(img, str) and img:
        img = img.replace("\\", "/").split("/")[-1]
    if not img:
        img = "cfg"

    bs = row.get("block_size", None)
    bs_txt = ""
    try:
        if bs is not None and pd.notna(bs):
            bs_txt = f"b{int(bs)}"
    except Exception:
        bs_txt = f"b{bs}" if bs is not None else ""

    kk = row.get("key_kind", "")
    pk = row.get("perm_kind", "")

    parts = [str(img)]
    if bs_txt:
        parts.append(bs_txt)

    if isinstance(kk, str) and kk:
        if isinstance(pk, str) and pk:
            parts.append(f"{kk}/{pk}")
        else:
            parts.append(kk)

    return "|".join(parts)


def pareto_frontier_mask(
    df: pd.DataFrame,
    xcol: str,
    ycol: str,
    *,
    minimize_x: bool = True,
    maximize_y: bool = True,
) -> pd.Series:
    # Fast 2D Pareto frontier for the common case: minimize x, maximize y.
    # For other directions, we flip signs to convert to the canonical form.
    if df.empty:
        return pd.Series(False, index=df.index)

    d = df[[xcol, ycol]].copy()
    d = d.dropna()
    if d.empty:
        return pd.Series(False, index=df.index)

    x = d[xcol].to_numpy(dtype=float)
    y = d[ycol].to_numpy(dtype=float)

    if not minimize_x:
        x = -x
    if not maximize_y:
        y = -y

    # Sort by x asc, then y desc
    order = np.lexsort((-y, x))
    x_s = x[order]
    y_s = y[order]

    front = np.zeros(len(order), dtype=bool)
    best_y = -np.inf
    for i, yy in enumerate(y_s):
        if yy > best_y + 1e-12:
            front[i] = True
            best_y = yy

    mask = pd.Series(False, index=df.index)
    idx = d.index.to_numpy()[order]
    mask.loc[idx[front]] = True
    return mask

# ----------------------------
# Configuration / Constants
# ----------------------------

DEFAULT_IDEAL_ENTROPY = 8.0
DEFAULT_IDEAL_NPCR = (1.0 - 1.0 / 256.0) * 100.0  # 99.609375

# Canonical metric column names expected by this pipeline.
CANON_SECURITY_METRICS = ["Entropy", "Corr_H"]
CANON_RUNTIME_METRICS = ["encrypt_ms"]
CANON_KEYSENS_METRICS = ["keysens_npcr"]
CANON_ROB_METRICS = ["psnr", "param", "disturb"]

# Common design-factor columns (not always all present)
CANON_KEYS = [
    "image_id",
    "spe_mode",
    "key_kind",
    "perm_kind",
    "block_size",
]

# Known alternative spellings (lower-case) -> canonical name
# Only applied when the alternative appears exactly once (to avoid silent ambiguity).
ALIASES: Dict[str, str] = {
    # mode
    "mode": "spe_mode",
    "spe_mode": "spe_mode",
    "spex_mode": "spe_mode",

    # security metrics
    "entropy": "Entropy",
    "ent": "Entropy",
    "corr_h": "Corr_H",
    "corrh": "Corr_H",
    "horizontal_correlation": "Corr_H",
    "corr_horizontal": "Corr_H",

    # runtime metric
    "encrypt_ms": "encrypt_ms",
    "encryption_time_ms": "encrypt_ms",
    "encryption_ms": "encrypt_ms",
    "time_ms": "encrypt_ms",
    "runtime_ms": "encrypt_ms",

    # keysens metric
    "keysens_npcr": "keysens_npcr",
    "npcr": "keysens_npcr",
    "npcr_percent": "keysens_npcr",

    # robustness
    "psnr": "psnr",
    "param": "param",
    "disturb": "disturb",
    "attack": "disturb",
}

# For merge key inference: do not treat these as keys
NON_KEY_COLS = set(
    ["Entropy", "Corr_H", "encrypt_ms", "keysens_npcr", "psnr", "param"] +
    [c.lower() for c in ["Entropy", "Corr_H", "encrypt_ms", "keysens_npcr", "psnr", "param"]]
)


# ----------------------------
# Data structures
# ----------------------------

@dataclass
class LoadedFrame:
    df: pd.DataFrame
    source_path: Path
    source_kind: str  # "raw" or "mean"

@dataclass
class DataBundle:
    security: LoadedFrame
    keysens: LoadedFrame
    runtime: Optional[LoadedFrame] = None
    robustness: Optional[LoadedFrame] = None

    # Diagnostics collected during loading/merging
    diagnostics: Dict[str, Any] = None  # type: ignore

    def __post_init__(self) -> None:
        if self.diagnostics is None:
            self.diagnostics = {}


# ----------------------------
# Logging helpers
# ----------------------------

def setup_logger(verbosity: int) -> None:
    level = logging.WARNING
    if verbosity == 1:
        level = logging.INFO
    elif verbosity >= 2:
        level = logging.DEBUG
    logging.basicConfig(
        level=level,
        format="[%(levelname)s] %(message)s",
    )


# ----------------------------
# Utilities: CSV loading & canonicalization
# ----------------------------

def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

def _lower_map(columns: Sequence[str]) -> Dict[str, str]:
    """
    Map lowercase stripped column name -> original column name.
    If collisions occur (e.g., 'Entropy' and 'entropy'), we keep the first occurrence
    and treat the situation as ambiguous later.
    """
    out: Dict[str, str] = {}
    for c in columns:
        key = c.strip().lower()
        if key not in out:
            out[key] = c
    return out

def canonicalize_columns(df: pd.DataFrame, df_name: str) -> pd.DataFrame:
    """
    Rename columns to canonical names using case-insensitive matching + known aliases.
    This function is conservative: it will not silently rename if ambiguity exists.
    """
    if df.empty:
        return df

    colmap_lower_to_orig = _lower_map(df.columns)
    rename: Dict[str, str] = {}

    # Build reverse mapping: canonical -> list of candidates present in DF
    canonical_to_present: Dict[str, List[str]] = {}

    for low, orig in colmap_lower_to_orig.items():
        if low in ALIASES:
            canon = ALIASES[low]
            canonical_to_present.setdefault(canon, []).append(orig)

    # Apply renames only when canonical maps to exactly 1 present column,
    # and that column is not already named canon.
    for canon, present_cols in canonical_to_present.items():
        if len(present_cols) == 1:
            orig = present_cols[0]
            if orig != canon:
                rename[orig] = canon
        else:
            # Ambiguous: multiple columns map to same canonical concept
            logging.debug(
                "[%s] Ambiguous alias mapping for %s: %s",
                df_name, canon, present_cols
            )

    if rename:
        df = df.rename(columns=rename)

    return df

def require_columns(df: pd.DataFrame, required: Sequence[str], df_name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"[{df_name}] missing required columns: {missing}")

def coerce_numeric(df: pd.DataFrame, cols: Sequence[str], df_name: str) -> pd.DataFrame:
    """
    Convert columns to numeric (float), coercing invalid values to NaN and dropping NaN rows.
    """
    out = df.copy()
    before = len(out)
    for c in cols:
        if c not in out.columns:
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=[c for c in cols if c in out.columns])
    dropped = before - len(out)
    if dropped > 0:
        logging.info("[%s] Dropped %d rows due to non-numeric/NaN in %s", df_name, dropped, list(cols))
    return out

def load_with_fallback(
    data_dir: Path,
    raw_filename: str,
    mean_filename: str,
    prefer_raw: bool,
    explicit_path: Optional[Path],
    name: str,
) -> LoadedFrame:
    """
    Load a dataframe from CSV.

    Resolution order:
      1) If explicit_path is provided: load it (required).
      2) Else if prefer_raw and raw exists: load raw.
      3) Else if mean exists: load mean.
      4) Else if raw exists: load raw.
      5) Else: raise.

    Returns LoadedFrame with source_kind in {"raw","mean"}.
    """
    if explicit_path is not None:
        if not explicit_path.exists():
            raise FileNotFoundError(f"[{name}] explicit path not found: {explicit_path}")
        df = _read_csv(explicit_path)
        df = canonicalize_columns(df, name)
        return LoadedFrame(df=df, source_path=explicit_path, source_kind="explicit")

    raw_path = data_dir / raw_filename
    mean_path = data_dir / mean_filename

    choices: List[Tuple[Path, str]] = []
    if prefer_raw:
        choices.append((raw_path, "raw"))
        choices.append((mean_path, "mean"))
    else:
        choices.append((mean_path, "mean"))
        choices.append((raw_path, "raw"))

    # Also allow whichever exists if the preferred does not.
    for path, kind in choices:
        if path.exists():
            df = _read_csv(path)
            df = canonicalize_columns(df, name)
            return LoadedFrame(df=df, source_path=path, source_kind=kind)

    raise FileNotFoundError(
        f"[{name}] neither {raw_filename} nor {mean_filename} exists under {data_dir}"
    )


# ----------------------------
# Statistics helpers
# ----------------------------

def _as_float_array(x: pd.Series | np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return arr[np.isfinite(arr)]

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cohen's d for independent samples (using pooled std).
    Returns NaN if not defined.
    """
    a = _as_float_array(a)
    b = _as_float_array(b)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    va = np.var(a, ddof=1)
    vb = np.var(b, ddof=1)
    pooled = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    if pooled == 0:
        return float("nan")
    return (np.mean(b) - np.mean(a)) / pooled  # positive means b > a

def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cliff's delta (non-parametric effect size).
    Returns in [-1, 1]. Positive means b tends to be larger than a.
    """
    a = _as_float_array(a)
    b = _as_float_array(b)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    # O(n*m) worst-case, but typical sizes are small; for safety, cap.
    if len(a) * len(b) > 3_000_000:
        # Approximate via ranks (inference): not implemented; prefer not to guess.
        # Instead, downsample deterministically for safety.
        rng = np.random.default_rng(0)
        a = rng.choice(a, size=min(len(a), 1500), replace=False)
        b = rng.choice(b, size=min(len(b), 1500), replace=False)
    gt = 0
    lt = 0
    for x in a:
        gt += int(np.sum(b > x))
        lt += int(np.sum(b < x))
    return (gt - lt) / (len(a) * len(b))

def bootstrap_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    func=np.mean,
    n_boot: int = 10000,
    ci: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """
    Bootstrap CI for (func(b) - func(a)).

    Returns: (delta, lo, hi).
    """
    a = _as_float_array(a)
    b = _as_float_array(b)
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sa = rng.choice(a, size=len(a), replace=True)
        sb = rng.choice(b, size=len(b), replace=True)
        boot[i] = func(sb) - func(sa)

    alpha = (1 - ci) / 2
    lo = float(np.quantile(boot, alpha))
    hi = float(np.quantile(boot, 1 - alpha))
    delta = float(func(b) - func(a))
    return delta, lo, hi

def holm_correction(pvals: Dict[str, float]) -> Dict[str, float]:
    """
    Holm-Bonferroni correction for multiple hypotheses.
    Input: dict(name -> p-value).
    Output: dict(name -> adjusted p-value).
    """
    items = [(k, v) for k, v in pvals.items() if np.isfinite(v)]
    m = len(items)
    if m == 0:
        return {k: float("nan") for k in pvals}
    items_sorted = sorted(items, key=lambda kv: kv[1])
    adjusted: Dict[str, float] = {}
    prev = 0.0
    for i, (k, p) in enumerate(items_sorted):
        adj = (m - i) * p
        adj = max(adj, prev)  # ensure monotonicity
        prev = adj
        adjusted[k] = min(adj, 1.0)
    # Preserve keys that were NaN
    for k, v in pvals.items():
        if not np.isfinite(v):
            adjusted[k] = float("nan")
    return adjusted

def describe_group(x: np.ndarray) -> Dict[str, float]:
    x = _as_float_array(x)
    if len(x) == 0:
        return dict(n=0, mean=float("nan"), median=float("nan"), std=float("nan"),
                    min=float("nan"), max=float("nan"), iqr=float("nan"))
    q1 = float(np.quantile(x, 0.25))
    q3 = float(np.quantile(x, 0.75))
    return dict(
        n=int(len(x)),
        mean=float(np.mean(x)),
        median=float(np.median(x)),
        std=float(np.std(x, ddof=1)) if len(x) >= 2 else 0.0,
        min=float(np.min(x)),
        max=float(np.max(x)),
        iqr=q3 - q1,
    )


# ----------------------------
# Merge logic (security <-> runtime)
# ----------------------------

def infer_merge_keys(sec: pd.DataFrame, run: pd.DataFrame) -> List[str]:
    """
    Infer sensible merge keys based on intersection of column names.
    Excludes known metric columns.
    """
    common = [c for c in sec.columns if c in run.columns]
    keys = []
    for c in common:
        if c in NON_KEY_COLS:
            continue
        if c.strip().lower() in NON_KEY_COLS:
            continue
        keys.append(c)
    # Heuristic: prefer canonical design-factor keys order
    ordered: List[str] = []
    for k in CANON_KEYS:
        if k in keys:
            ordered.append(k)
    for k in keys:
        if k not in ordered:
            ordered.append(k)
    return ordered

def merge_security_runtime(sec: pd.DataFrame, run: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Attempt to merge security and runtime to align encrypt_ms with Entropy at row-level.

    Returns (merged_df, diagnostics). If merge is not possible, returns an empty merged_df and
    diagnostics describing why.
    """
    diag: Dict[str, Any] = {
        "merge_possible": False,
        "merge_keys": [],
        "sec_rows": int(len(sec)),
        "run_rows": int(len(run)),
        "merged_rows": 0,
        "sec_unmatched_est": None,
        "run_unmatched_est": None,
        "note": "",
    }

    keys = infer_merge_keys(sec, run)
    diag["merge_keys"] = keys

    if len(keys) == 0:
        diag["note"] = "No common non-metric keys between security and runtime."
        return pd.DataFrame(), diag

    # A valid merge requires at least spe_mode + one more discriminator in most datasets.
    # However, we allow spe_mode-only merges but mark them as weak alignment.
    weak_alignment = (keys == ["spe_mode"])
    if weak_alignment:
        diag["note"] = "Only 'spe_mode' is available as a merge key; alignment is weak (mode-level)."

    try:
        merged = pd.merge(sec, run, on=keys, how="inner", suffixes=("", "_run"))
    except Exception as e:
        diag["note"] = f"Merge failed: {e}"
        return pd.DataFrame(), diag

    diag["merge_possible"] = True
    diag["merged_rows"] = int(len(merged))

    # Estimate unmatched rates using left/right merge indicators
    try:
        m_left = pd.merge(sec[keys].drop_duplicates(), run[keys].drop_duplicates(), on=keys, how="left", indicator=True)
        diag["sec_unmatched_est"] = float(np.mean(m_left["_merge"] == "left_only"))
        m_right = pd.merge(run[keys].drop_duplicates(), sec[keys].drop_duplicates(), on=keys, how="left", indicator=True)
        diag["run_unmatched_est"] = float(np.mean(m_right["_merge"] == "left_only"))
    except Exception:
        pass

    diag["weak_alignment"] = bool(weak_alignment)
    return merged, diag


# ----------------------------
# Plot style helpers
# ----------------------------

def set_plot_style() -> None:
    if _HAS_SEABORN:
        sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)  # type: ignore
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["figure.dpi"] = 150


def _save_figure(fig: plt.Figure, out_base: Path, formats: Sequence[str], dpi: int) -> List[Path]:
    out_paths: List[Path] = []
    for fmt in formats:
        p = out_base.with_suffix("." + fmt)
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        out_paths.append(p)
    return out_paths


# ----------------------------
# Figure builders
# ----------------------------

def build_figure_comprehensive(
    bundle: DataBundle,
    out_base: Path,
    formats: Sequence[str],
    dpi: int,
    ideal_entropy: float,
    ideal_npcr: float,
    logx: bool,
) -> List[Path]:
    """
    comprehensive_4px_proof:
      (A) Entropy distribution by spe_mode
      (B) encrypt_ms vs Entropy scatter (merged if possible)
      (C) Minimum observed Entropy (worst-case floor)
      (D) NPCR distribution by spe_mode
      (E) encrypt_ms by block_size (mean ± 95% CI)
    """
    sec = bundle.security.df.copy()
    ks = bundle.keysens.df.copy()
    run = bundle.runtime.df.copy() if bundle.runtime is not None else None

    # Basic requirements
    require_columns(sec, ["spe_mode", "Entropy"], "security")
    require_columns(ks, ["spe_mode", "keysens_npcr"], "keysens")
    sec = coerce_numeric(sec, ["Entropy"], "security")
    ks = coerce_numeric(ks, ["keysens_npcr"], "keysens")

    if run is not None:
        require_columns(run, ["spe_mode", "encrypt_ms"], "runtime")
        run = coerce_numeric(run, ["encrypt_ms"], "runtime")

    fig = plt.figure(figsize=(20, 18))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.1])

    # (A) Entropy distribution
    axA = fig.add_subplot(gs[0, 0])
    if _HAS_SEABORN:
        sns.boxplot(data=sec, x="spe_mode", y="Entropy", ax=axA, showfliers=True)  # type: ignore
        # Overlay jitter for density perception
        sns.stripplot(data=sec, x="spe_mode", y="Entropy", ax=axA, color="black", alpha=0.25, size=3, jitter=0.25)  # type: ignore
    else:
        modes = sorted(sec["spe_mode"].unique())
        groups = [sec.loc[sec["spe_mode"] == m, "Entropy"].values for m in modes]
        axA.boxplot(groups, labels=modes, showfliers=True)
    axA.set_title("(A) Entropy Distribution")
    axA.set_xlabel("spe_mode")
    axA.set_ylabel("Entropy")
    # Dynamic ylim with padding
    y_min = float(sec["Entropy"].min())
    y_max = float(sec["Entropy"].max())
    pad = (y_max - y_min) * 0.05 if y_max > y_min else 0.01
    axA.set_ylim(y_min - pad, y_max + pad)
    axA.axhline(ideal_entropy, linestyle="--", linewidth=1, alpha=0.6, label=f"Ideal ({ideal_entropy})")
    axA.legend(loc="lower right")

    # (B) Cost-benefit scatter: runtime vs entropy
    axB = fig.add_subplot(gs[0, 1])
    merged = pd.DataFrame()
    merge_diag: Dict[str, Any] = {"merge_possible": False, "note": "runtime not provided"}
    if run is not None:
        merged, merge_diag = merge_security_runtime(sec, run)
    bundle.diagnostics["sec_runtime_merge"] = merge_diag

    if run is None:
        axB.text(0.5, 0.5, "runtime.csv not provided\n(panel skipped)", ha="center", va="center")
        axB.set_axis_off()
    else:
        if merge_diag.get("merge_possible") and len(merged) > 0:
            # Use true merged rows
            plot_df = merged.copy()
            # Ensure required columns
            require_columns(plot_df, ["encrypt_ms", "Entropy", "spe_mode"], "merged")
            if _HAS_SEABORN:
                sns.scatterplot(data=plot_df, x="encrypt_ms", y="Entropy", hue="spe_mode", style="spe_mode",
                                ax=axB, s=80, alpha=0.7)  # type: ignore
            else:
                for m, marker in [("3px", "o"), ("4px", "x")]:
                    sub = plot_df[plot_df["spe_mode"] == m]
                    if len(sub) == 0:
                        continue
                    axB.scatter(sub["encrypt_ms"], sub["Entropy"], marker=marker, label=m, alpha=0.7)
                axB.legend()
            axB.set_title("(B) Cost-Benefit: Encryption Time vs Entropy (Row-aligned)")
            # Annotate Pareto-frontier configs (fast & high entropy) with collision-avoiding labels
            try:
                _to_label = []
                for _m in ["3px", "4px"]:
                    _sub = plot_df[plot_df["spe_mode"] == _m].dropna(subset=["encrypt_ms", "Entropy"]) if "spe_mode" in plot_df.columns else plot_df.dropna(subset=["encrypt_ms", "Entropy"])
                    if len(_sub) == 0:
                        continue
                    _mask = pareto_frontier_mask(_sub, xcol="encrypt_ms", ycol="Entropy", minimize_x=True, maximize_y=True)
                    _front = _sub.loc[_mask].sort_values(["encrypt_ms", "Entropy"], ascending=[True, False]).head(6)
                    _to_label.append(_front)
                if _to_label:
                    _lab = pd.concat(_to_label, axis=0)
                    _points = [(float(r["encrypt_ms"]), float(r["Entropy"]), make_cfg_label(r)) for _, r in _lab.iterrows()]
                    smart_annotate(axB, _points, fontsize=8)
            except Exception:
                pass

        else:
            # Fall back: plot runtime with mode-level entropy proxy (explicitly labelled)
            ent_by_mode = sec.groupby("spe_mode")["Entropy"].mean()
            plot_df = run.copy()
            plot_df["Entropy_proxy"] = plot_df["spe_mode"].map(ent_by_mode)
            if _HAS_SEABORN:
                sns.scatterplot(data=plot_df, x="encrypt_ms", y="Entropy_proxy", hue="spe_mode", style="spe_mode",
                                ax=axB, s=80, alpha=0.7)  # type: ignore
            else:
                for m, marker in [("3px", "o"), ("4px", "x")]:
                    sub = plot_df[plot_df["spe_mode"] == m]
                    if len(sub) == 0:
                        continue
                    axB.scatter(sub["encrypt_ms"], sub["Entropy_proxy"], marker=marker, label=m, alpha=0.7)
                axB.legend()
            axB.set_title("(B) Cost-Benefit: Encryption Time vs Entropy (Mode-level proxy)")
            axB.text(0.02, 0.02, "NOTE: mode-level proxy (no row-level join keys found)",
                     transform=axB.transAxes, fontsize=9, color="darkred", va="bottom")

        axB.set_xlabel("Encryption Time (ms) - left is faster")
        axB.set_ylabel("Entropy - higher is better")
        if logx:
            axB.set_xscale("log")
            axB.set_xlabel("Encryption Time (ms, log scale) - left is faster")

        # Annotate ideal zone
        try:
            x0 = float(run["encrypt_ms"].min())
            y0 = float(sec["Entropy"].max())
            axB.text(x0, y0, "  Ideal Zone\n(Fast & Secure)", color="green", fontweight="bold", va="top")
        except Exception:
            pass

    # (C) Weakest link: min entropy by mode
    axC = fig.add_subplot(gs[1, 0])
    min_entropy = sec.groupby("spe_mode")["Entropy"].min().reset_index()
    if _HAS_SEABORN:
        sns.barplot(data=min_entropy, x="spe_mode", y="Entropy", ax=axC)  # type: ignore
    else:
        axC.bar(min_entropy["spe_mode"], min_entropy["Entropy"])
    axC.set_title('(C) "Weakest Link": Minimum Observed Entropy')
    axC.set_xlabel("spe_mode")
    axC.set_ylabel("Minimum Entropy (higher floor is safer)")
    y_min = float(min_entropy["Entropy"].min())
    y_max = float(min_entropy["Entropy"].max())
    pad = (y_max - y_min) * 0.2 if y_max > y_min else 0.01
    axC.set_ylim(y_min - pad, y_max + pad)

    # (D) NPCR distribution
    axD = fig.add_subplot(gs[1, 1])
    if _HAS_SEABORN:
        sns.violinplot(data=ks, x="spe_mode", y="keysens_npcr", ax=axD, inner="quartile", cut=0)  # type: ignore
        sns.stripplot(data=ks, x="spe_mode", y="keysens_npcr", ax=axD, color="black", alpha=0.25, size=2, jitter=0.25)  # type: ignore
    else:
        modes = sorted(ks["spe_mode"].unique())
        data = [ks.loc[ks["spe_mode"] == m, "keysens_npcr"].values for m in modes]
        axD.violinplot(data, showmeans=True, showextrema=True)
        axD.set_xticks(np.arange(1, len(modes) + 1))
        axD.set_xticklabels(modes)
    axD.set_title("(D) Key Sensitivity Stability (NPCR)")
    axD.set_xlabel("spe_mode")
    axD.set_ylabel("NPCR (%)")
    axD.axhline(ideal_npcr, linestyle="--", linewidth=1, alpha=0.7, label=f"Theoretical ideal ({ideal_npcr:.4f}%)")
    axD.legend(loc="lower right")

    # (E) Runtime by block_size
    axE = fig.add_subplot(gs[2, :])
    if run is None:
        axE.text(0.5, 0.5, "runtime.csv not provided\n(panel skipped)", ha="center", va="center")
        axE.set_axis_off()
    else:
        if "block_size" not in run.columns:
            axE.text(0.5, 0.5, "runtime.csv has no block_size column\n(panel skipped)", ha="center", va="center")
            axE.set_axis_off()
        else:
            # Use seaborn mean±CI when available
            if _HAS_SEABORN:
                sns.barplot(data=run, x="block_size", y="encrypt_ms", hue="spe_mode", ax=axE, ci=95, capsize=0.15)  # type: ignore
            else:
                grp = run.groupby(["block_size", "spe_mode"])["encrypt_ms"]
                mean = grp.mean().unstack("spe_mode")
                x = np.arange(len(mean.index))
                width = 0.35
                if "3px" in mean.columns:
                    axE.bar(x - width/2, mean["3px"].values, width=width, label="3px")
                if "4px" in mean.columns:
                    axE.bar(x + width/2, mean["4px"].values, width=width, label="4px")
                axE.set_xticks(x)
                axE.set_xticklabels(mean.index.astype(str))
                axE.legend()
            axE.set_title("(E) Computational Cost: Encryption Time by Block Size (mean ± 95% CI)")
            axE.set_xlabel("block_size")
            axE.set_ylabel("Time (ms)")

    fig.tight_layout()
    saved = _save_figure(fig, out_base, formats=formats, dpi=dpi)
    plt.close(fig)
    return saved


def build_figure_multimedia(
    bundle: DataBundle,
    out_base: Path,
    formats: Sequence[str],
    dpi: int,
    ideal_entropy: float,
    ideal_npcr: float,
    attacks: Sequence[str],
) -> List[Path]:
    """
    multimedia_security_analysis:
      (A) Entropy stability by block_size within spe_mode
      (B) NPCR heatmap (key_kind x perm_kind) – optionally faceted by spe_mode
      (C) Robustness PSNR vs param under selected attacks
      (D) Security trade-off: Entropy vs Corr_H (invert y)
      (E) NPCR by key_kind with CI, hue spe_mode
    """
    sec = bundle.security.df.copy()
    ks = bundle.keysens.df.copy()
    rob = bundle.robustness.df.copy() if bundle.robustness is not None else None

    require_columns(sec, ["spe_mode", "Entropy"], "security")
    require_columns(ks, ["keysens_npcr"], "keysens")
    sec = coerce_numeric(sec, ["Entropy"], "security")
    ks = coerce_numeric(ks, ["keysens_npcr"], "keysens")

    fig = plt.figure(figsize=(22, 18))
    gs = fig.add_gridspec(3, 2)

    # (A) Entropy stability by block_size (if available)
    axA = fig.add_subplot(gs[0, 0])
    if "block_size" in sec.columns and _HAS_SEABORN:
        sns.boxplot(data=sec, x="spe_mode", y="Entropy", hue="block_size", ax=axA, showfliers=False)  # type: ignore
        axA.legend(loc="lower right", title="Block Size")
    else:
        # fallback: plain boxplot by mode
        if _HAS_SEABORN:
            sns.boxplot(data=sec, x="spe_mode", y="Entropy", ax=axA, showfliers=False)  # type: ignore
        else:
            modes = sorted(sec["spe_mode"].unique())
            groups = [sec.loc[sec["spe_mode"] == m, "Entropy"].values for m in modes]
            axA.boxplot(groups, labels=modes, showfliers=False)
    axA.set_title("(A) Entropy Stability Distribution: 3px vs 4px")
    axA.set_ylabel("Entropy")
    axA.axhline(ideal_entropy, color="r", linestyle="--", alpha=0.5, label=f"Ideal ({ideal_entropy})")
    axA.legend(loc="lower right")

    # (B) NPCR heatmap key_kind x perm_kind, optionally split by spe_mode
    # We'll create sub-axes inside this grid cell if possible.
    outer_axB = fig.add_subplot(gs[0, 1])
    outer_axB.set_axis_off()

    # Determine if we can facet by mode
    can_facet_mode = ("spe_mode" in ks.columns) and (len(ks["spe_mode"].unique()) >= 2) and ("key_kind" in ks.columns) and ("perm_kind" in ks.columns)
    if ("key_kind" in ks.columns) and ("perm_kind" in ks.columns):
        if can_facet_mode and _HAS_SEABORN:
            sub_gs = gs[0, 1].subgridspec(1, 2, wspace=0.25)
            modes = [m for m in ["3px", "4px"] if m in ks["spe_mode"].unique()]
            if len(modes) < 2:
                modes = sorted(ks["spe_mode"].unique())
            for i, m in enumerate(modes[:2]):
                ax = fig.add_subplot(sub_gs[0, i])
                pivot = ks[ks["spe_mode"] == m].pivot_table(index="key_kind", columns="perm_kind", values="keysens_npcr", aggfunc="mean")
                sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis", ax=ax,
                            cbar=(i == len(modes[:2]) - 1), cbar_kws={"label": "NPCR (%)"} if i == len(modes[:2]) - 1 else None)  # type: ignore
                ax.set_title(f"(B{i+1}) NPCR Heatmap ({m})")
                ax.set_xlabel("perm_kind")
                ax.set_ylabel("key_kind")
        else:
            ax = fig.add_subplot(gs[0, 1])
            pivot = ks.pivot_table(index="key_kind", columns="perm_kind", values="keysens_npcr", aggfunc="mean")
            if _HAS_SEABORN:
                sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis", ax=ax, cbar_kws={"label": "NPCR (%)"})  # type: ignore
            else:
                im = ax.imshow(pivot.values, aspect="auto")
                ax.set_xticks(np.arange(len(pivot.columns)))
                ax.set_xticklabels(pivot.columns)
                ax.set_yticks(np.arange(len(pivot.index)))
                ax.set_yticklabels(pivot.index)
                for r in range(pivot.shape[0]):
                    for c in range(pivot.shape[1]):
                        ax.text(c, r, f"{pivot.values[r, c]:.2f}", ha="center", va="center", fontsize=9)
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="NPCR (%)")
            ax.set_title("(B) Key Sensitivity (NPCR) Heatmap")
            ax.set_xlabel("perm_kind")
            ax.set_ylabel("key_kind")
    else:
        ax = fig.add_subplot(gs[0, 1])
        ax.text(0.5, 0.5, "keysens: missing key_kind/perm_kind\n(heatmap skipped)", ha="center", va="center")
        ax.set_axis_off()

    # (C) Robustness PSNR degradation
    axC = fig.add_subplot(gs[1, :])
    if rob is None:
        axC.text(0.5, 0.5, "robustness.csv not provided\n(panel skipped)", ha="center", va="center")
        axC.set_axis_off()
    else:
        rob = canonicalize_columns(rob, "robustness")
        require_columns(rob, ["spe_mode", "disturb", "param", "psnr"], "robustness")
        rob = coerce_numeric(rob, ["param", "psnr"], "robustness")
        # Filter to selected attacks if present; otherwise pick top 2 by frequency.
        available_attacks = list(rob["disturb"].dropna().unique())
        selected = [a for a in attacks if a in available_attacks]
        if len(selected) == 0:
            selected = list(rob["disturb"].value_counts().index[:2])
        rob_plot = rob[rob["disturb"].isin(selected)].copy()

        if _HAS_SEABORN:
            sns.lineplot(data=rob_plot, x="param", y="psnr", hue="spe_mode", style="disturb",
                         markers=True, dashes=False, ax=axC, ci=95)  # type: ignore
        else:
            for (m, d), sub in rob_plot.groupby(["spe_mode", "disturb"]):
                sub = sub.sort_values("param")
                axC.plot(sub["param"], sub["psnr"], marker="o", label=f"{m}-{d}")
            axC.legend()
        axC.set_title("(C) Robustness Analysis: PSNR Degradation under Attacks")
        axC.set_xlabel("Attack Intensity (param)")
        axC.set_ylabel("PSNR (dB)")

    # (D) Security trade-off: Entropy vs Corr_H
    axD = fig.add_subplot(gs[2, 0])
    if "Corr_H" not in sec.columns:
        axD.text(0.5, 0.5, "security: missing Corr_H\n(panel skipped)", ha="center", va="center")
        axD.set_axis_off()
    else:
        sec = coerce_numeric(sec, ["Corr_H"], "security")
        if _HAS_SEABORN:
            # If key_kind exists, use it as style for more granularity
            kwargs = dict(data=sec, x="Entropy", y="Corr_H", hue="spe_mode", ax=axD, s=70, alpha=0.7)
            if "key_kind" in sec.columns:
                kwargs["style"] = "key_kind"
            sns.scatterplot(**kwargs)  # type: ignore
        else:
            for m, marker in [("3px", "o"), ("4px", "x")]:
                sub = sec[sec["spe_mode"] == m]
                axD.scatter(sub["Entropy"], sub["Corr_H"], marker=marker, label=m, alpha=0.7)
            axD.legend()
        axD.set_title("(D) Security Trade-off: Entropy vs Horizontal Correlation")
        # Annotate Pareto-frontier configs (high entropy & low corr) with collision-avoiding labels
        try:
            _to_label = []
            for _m in ["3px", "4px"]:
                _sub = sec[sec["spe_mode"] == _m].dropna(subset=["Entropy", "Corr_H"]) if "spe_mode" in sec.columns else sec.dropna(subset=["Entropy", "Corr_H"])
                if len(_sub) == 0:
                    continue
                # Frontier in (Corr_H minimize, Entropy maximize)
                _mask = pareto_frontier_mask(_sub, xcol="Corr_H", ycol="Entropy", minimize_x=True, maximize_y=True)
                _front = _sub.loc[_mask].sort_values(["Corr_H", "Entropy"], ascending=[True, False]).head(6)
                _to_label.append(_front)
            if _to_label:
                _lab = pd.concat(_to_label, axis=0)
                _points = [(float(r["Entropy"]), float(r["Corr_H"]), make_cfg_label(r)) for _, r in _lab.iterrows()]
                smart_annotate(axD, _points, fontsize=8)
        except Exception:
            pass

        axD.set_xlabel("Entropy (higher is better)")
        axD.set_ylabel("Horizontal Correlation (lower is better)")
        axD.invert_yaxis()

        # Ideal zone annotation (top-right due to inverted y)
        try:
            axD.text(float(sec["Entropy"].max()), float(sec["Corr_H"].min()),
                     "  Ideal Zone\n(High Entropy & Low Corr)",
                     color="green", fontweight="bold", va="top", ha="right")
        except Exception:
            pass

    # (E) Overall NPCR by key_kind
    axE = fig.add_subplot(gs[2, 1])
    if ("key_kind" in ks.columns) and ("spe_mode" in ks.columns) and _HAS_SEABORN:
        sns.barplot(data=ks, x="key_kind", y="keysens_npcr", hue="spe_mode", ax=axE, ci=95, capsize=0.12)  # type: ignore
        axE.axhline(ideal_npcr, color="r", linestyle="--", alpha=0.5, label=f"Ideal ({ideal_npcr:.2f}%)")
        axE.legend(loc="lower right", title="spe_mode")
    else:
        # Fallback: overall distribution without key_kind
        if _HAS_SEABORN and "spe_mode" in ks.columns:
            sns.boxplot(data=ks, x="spe_mode", y="keysens_npcr", ax=axE)  # type: ignore
        else:
            axE.text(0.5, 0.5, "keysens: missing key_kind or spe_mode\n(panel simplified)", ha="center", va="center")
        axE.axhline(ideal_npcr, color="r", linestyle="--", alpha=0.5)
    axE.set_title("(E) Overall Sensitivity (NPCR) by Key Algorithm")
    axE.set_xlabel("key_kind")
    axE.set_ylabel("NPCR (%)")
    axE.set_ylim(max(0, float(ks["keysens_npcr"].min()) - 2), min(100.0, float(ks["keysens_npcr"].max()) + 2))

    fig.tight_layout()
    saved = _save_figure(fig, out_base, formats=formats, dpi=dpi)
    plt.close(fig)
    return saved


def build_figure_superiority(
    bundle: DataBundle,
    out_base: Path,
    formats: Sequence[str],
    dpi: int,
    ideal_entropy: float,
    attack: str,
) -> List[Path]:
    """
    proof_of_4px_superiority:
      (A) Robustness decay curve for the chosen attack (default: saltpepper)
      (B) Entropy stability comparison (zoomed)
      (C) Quantified drop (PSNR at min param - PSNR at max param) by key_kind (if present)
    """
    sec = bundle.security.df.copy()
    rob = bundle.robustness.df.copy() if bundle.robustness is not None else None

    require_columns(sec, ["spe_mode", "Entropy"], "security")
    sec = coerce_numeric(sec, ["Entropy"], "security")

    fig = plt.figure(figsize=(22, 12))
    gs = fig.add_gridspec(2, 2)

    # (A) Robustness decay
    axA = fig.add_subplot(gs[0, :])
    if rob is None:
        axA.text(0.5, 0.5, "robustness.csv not provided\n(panel skipped)", ha="center", va="center")
        axA.set_axis_off()
        pivot_drop = pd.DataFrame()
    else:
        rob = canonicalize_columns(rob, "robustness")
        require_columns(rob, ["spe_mode", "disturb", "param", "psnr"], "robustness")
        rob = coerce_numeric(rob, ["param", "psnr"], "robustness")
        if attack not in rob["disturb"].unique():
            # Pick the most frequent attack as fallback
            attack = str(rob["disturb"].value_counts().index[0])

        plot_df = rob[rob["disturb"] == attack].copy()
        if _HAS_SEABORN:
            sns.lineplot(data=plot_df, x="param", y="psnr", hue="spe_mode", style="spe_mode",
                         markers=True, dashes=False, linewidth=2.5, ax=axA, ci=95)  # type: ignore
        else:
            for m in sorted(plot_df["spe_mode"].unique()):
                sub = plot_df[plot_df["spe_mode"] == m].sort_values("param")
                axA.plot(sub["param"], sub["psnr"], marker="o", label=m)
            axA.legend()
        axA.set_title(f"(A) Robustness Decay Analysis: {attack}")
        axA.set_xlabel("Attack Intensity (param)")
        axA.set_ylabel("PSNR (dB) - higher is better")

        # Build drop table for (C)
        pivot = plot_df.pivot_table(index=[c for c in ["spe_mode", "key_kind"] if c in plot_df.columns],
                                    columns="param", values="psnr", aggfunc="mean")
        if pivot.shape[1] >= 2:
            min_p = float(pivot.columns.min())
            max_p = float(pivot.columns.max())
            pivot_drop = pivot.copy()
            pivot_drop["Drop_dB"] = pivot_drop[min_p] - pivot_drop[max_p]
            pivot_drop = pivot_drop.reset_index()
            pivot_drop["min_param"] = min_p
            pivot_drop["max_param"] = max_p
        else:
            pivot_drop = pd.DataFrame()

    # (B) Entropy stability (zoomed view)
    axB = fig.add_subplot(gs[1, 0])
    if _HAS_SEABORN:
        sns.boxplot(data=sec, x="spe_mode", y="Entropy", ax=axB, showfliers=True)  # type: ignore
        sns.stripplot(data=sec, x="spe_mode", y="Entropy", ax=axB, color="black", alpha=0.25, size=3, jitter=0.25)  # type: ignore
    else:
        modes = sorted(sec["spe_mode"].unique())
        groups = [sec.loc[sec["spe_mode"] == m, "Entropy"].values for m in modes]
        axB.boxplot(groups, labels=modes, showfliers=True)
    axB.set_title("(B) Entropy Stability Comparison (zoomed)")
    axB.set_xlabel("spe_mode")
    axB.set_ylabel("Entropy")
    axB.axhline(ideal_entropy, color="green", linestyle="--", alpha=0.7, label=f"Ideal ({ideal_entropy})")

    # Zoom around observed range with a tighter padding
    y_min = float(sec["Entropy"].quantile(0.05))
    y_max = float(sec["Entropy"].quantile(0.95))
    pad = (y_max - y_min) * 0.2 if y_max > y_min else 0.01
    axB.set_ylim(y_min - pad, y_max + pad)
    axB.legend(loc="lower right")
    axB.text(0.5, y_min - pad/2, "Smaller spread = higher stability", ha="center", color="gray")

    # (C) PSNR drop by key_kind (if available)
    axC = fig.add_subplot(gs[1, 1])
    if pivot_drop.empty:
        axC.text(0.5, 0.5, "robustness: insufficient data for drop analysis\n(panel skipped)", ha="center", va="center")
        axC.set_axis_off()
    else:
        title = "(C) Performance Drop (min param → max param)"
        if "min_param" in pivot_drop.columns and "max_param" in pivot_drop.columns:
            min_p = float(pivot_drop["min_param"].iloc[0])
            max_p = float(pivot_drop["max_param"].iloc[0])
            title = f"(C) Performance Drop from Param {min_p:g} to {max_p:g}"
        if _HAS_SEABORN and ("key_kind" in pivot_drop.columns):
            sns.barplot(data=pivot_drop, x="key_kind", y="Drop_dB", hue="spe_mode", ax=axC, ci=95, capsize=0.12)  # type: ignore
            axC.legend(title="spe_mode")
        else:
            # Fallback: bar by mode only
            grp = pivot_drop.groupby("spe_mode")["Drop_dB"].mean()
            axC.bar(grp.index, grp.values)
        axC.set_title(title)
        axC.set_xlabel("Key Algorithm" if "key_kind" in pivot_drop.columns else "spe_mode")
        axC.set_ylabel("PSNR Loss (dB) - lower is better")

    fig.tight_layout()
    saved = _save_figure(fig, out_base, formats=formats, dpi=dpi)
    plt.close(fig)
    return saved


def build_figure_pareto_frontier(
    bundle: DataBundle,
    out_base: Path,
    formats: Sequence[str],
    dpi: int,
) -> List[Path]:
    """
    Extra (optional):
      Pareto frontier for encrypt_ms (lower is better) vs Entropy (higher is better),
      per spe_mode.

    Requires a row-aligned merge between security and runtime.
    """
    if bundle.runtime is None:
        return []
    sec = bundle.security.df.copy()
    run = bundle.runtime.df.copy()

    require_columns(sec, ["Entropy", "spe_mode"], "security")
    require_columns(run, ["encrypt_ms", "spe_mode"], "runtime")
    sec = coerce_numeric(sec, ["Entropy"], "security")
    run = coerce_numeric(run, ["encrypt_ms"], "runtime")

    merged, diag = merge_security_runtime(sec, run)
    bundle.diagnostics["pareto_merge"] = diag
    if not diag.get("merge_possible") or merged.empty:
        logging.info("[pareto] merge not possible; skipping pareto plot.")
        return []

    # Pareto points: minimize encrypt_ms, maximize Entropy.
    df = merged[["encrypt_ms", "Entropy", "spe_mode"]].copy()
    df = df.dropna()

    def pareto_front(points: np.ndarray) -> np.ndarray:
        # points: [encrypt_ms, Entropy]
        # A point is Pareto-optimal if no other point has <= time and >= entropy with strict improvement in one.
        n = points.shape[0]
        is_opt = np.ones(n, dtype=bool)
        for i in range(n):
            if not is_opt[i]:
                continue
            t_i, e_i = points[i]
            dominates = (points[:, 0] <= t_i) & (points[:, 1] >= e_i) & ((points[:, 0] < t_i) | (points[:, 1] > e_i))
            if np.any(dominates):
                is_opt[i] = False
        return is_opt

    fig, ax = plt.subplots(figsize=(10, 7))
    if _HAS_SEABORN:
        sns.scatterplot(data=df, x="encrypt_ms", y="Entropy", hue="spe_mode", style="spe_mode", s=60, alpha=0.6, ax=ax)  # type: ignore
    else:
        for m, marker in [("3px", "o"), ("4px", "x")]:
            sub = df[df["spe_mode"] == m]
            ax.scatter(sub["encrypt_ms"], sub["Entropy"], marker=marker, label=m, alpha=0.6)
        ax.legend()

    # Frontier per mode
    for m in sorted(df["spe_mode"].unique()):
        sub = df[df["spe_mode"] == m][["encrypt_ms", "Entropy"]].to_numpy()
        if len(sub) < 2:
            continue
        mask = pareto_front(sub)
        front = sub[mask]
        # Sort by time for plotting
        front = front[np.argsort(front[:, 0])]
        ax.plot(front[:, 0], front[:, 1], linewidth=2, label=f"{m} Pareto frontier")

    ax.set_title("Pareto Frontier: Encryption Time vs Entropy (lower time, higher entropy)")
    # Annotate a small number of Pareto-frontier points with collision-avoiding labels
    try:
        _to_label = []
        for _m in ["3px", "4px"]:
            _sub = df[df["spe_mode"] == _m].dropna(subset=["encrypt_ms", "Entropy"]) if "spe_mode" in df.columns else df.dropna(subset=["encrypt_ms", "Entropy"])
            if len(_sub) == 0:
                continue
            _mask = pareto_frontier_mask(_sub, xcol="encrypt_ms", ycol="Entropy", minimize_x=True, maximize_y=True)
            _front = _sub.loc[_mask].sort_values(["encrypt_ms", "Entropy"], ascending=[True, False]).head(8)
            _to_label.append(_front)
        if _to_label:
            _lab = pd.concat(_to_label, axis=0)
            _points = [(float(r["encrypt_ms"]), float(r["Entropy"]), make_cfg_label(r)) for _, r in _lab.iterrows()]
            smart_annotate(ax, _points, fontsize=8)
    except Exception:
        pass

    # Annotate frontier points with collision-avoiding labels
    try:
        _to_label = []
        for _m in ["3px", "4px"]:
            _sub = df[df["spe_mode"] == _m].dropna(subset=["encrypt_ms", "Entropy"]) if "spe_mode" in df.columns else df.dropna(subset=["encrypt_ms", "Entropy"])
            if len(_sub) == 0:
                continue
            _mask = pareto_frontier_mask(_sub, xcol="encrypt_ms", ycol="Entropy", minimize_x=True, maximize_y=True)
            _front = _sub.loc[_mask].sort_values(["encrypt_ms", "Entropy"], ascending=[True, False]).head(8)
            _to_label.append(_front)
        if _to_label:
            _lab = pd.concat(_to_label, axis=0)
            _points = [(float(r["encrypt_ms"]), float(r["Entropy"]), make_cfg_label(r)) for _, r in _lab.iterrows()]
            smart_annotate(ax, _points, fontsize=8)
    except Exception:
        pass

    ax.set_xlabel("encrypt_ms (lower is better)")
    ax.set_ylabel("Entropy (higher is better)")
    ax.legend()

    fig.tight_layout()
    saved = _save_figure(fig, out_base, formats=formats, dpi=dpi)
    plt.close(fig)
    return saved


# ----------------------------
# Report generation
# ----------------------------

def compute_mode_comparison(
    df: pd.DataFrame,
    metric: str,
    higher_is_better: bool,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """
    Compare 3px vs 4px for a single metric with tests + effect sizes + bootstrap CI.
    """
    out: Dict[str, Any] = {
        "metric": metric,
        "higher_is_better": bool(higher_is_better),
        "groups": {},
        "delta_mean": None,
        "delta_mean_ci": None,
        "delta_median": None,
        "delta_median_ci": None,
        "welch_t_p": None,
        "mannwhitney_p": None,
        "cohens_d": None,
        "cliffs_delta": None,
    }

    if "spe_mode" not in df.columns or metric not in df.columns:
        out["note"] = "missing required columns"
        return out

    a = _as_float_array(df[df["spe_mode"] == "3px"][metric])
    b = _as_float_array(df[df["spe_mode"] == "4px"][metric])

    out["groups"]["3px"] = describe_group(a)
    out["groups"]["4px"] = describe_group(b)

    # Tests (only if both have at least 2 samples)
    if len(a) >= 2 and len(b) >= 2:
        try:
            out["welch_t_p"] = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
        except Exception:
            out["welch_t_p"] = float("nan")
        try:
            out["mannwhitney_p"] = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
        except Exception:
            out["mannwhitney_p"] = float("nan")

    out["cohens_d"] = float(cohens_d(a, b))
    out["cliffs_delta"] = float(cliffs_delta(a, b))

    # Bootstrap CI for mean/median deltas
    delta_mean, lo_mean, hi_mean = bootstrap_diff_ci(a, b, func=np.mean, n_boot=n_boot, seed=seed)
    out["delta_mean"] = delta_mean
    out["delta_mean_ci"] = [lo_mean, hi_mean]
    delta_med, lo_med, hi_med = bootstrap_diff_ci(a, b, func=np.median, n_boot=n_boot, seed=seed)
    out["delta_median"] = delta_med
    out["delta_median_ci"] = [lo_med, hi_med]

    # Directional interpretation flags (no claims; just arithmetic)
    if np.isfinite(delta_mean):
        out["delta_mean_direction"] = "4px>3px" if delta_mean > 0 else ("4px<3px" if delta_mean < 0 else "equal")
        if not higher_is_better:
            out["delta_mean_direction"] = "4px better (lower)" if delta_mean < 0 else ("3px better (lower)" if delta_mean > 0 else "equal")

    return out

def robustness_metrics(
    rob: pd.DataFrame,
    attack: str,
    group_cols: Sequence[str],
) -> pd.DataFrame:
    """
    Compute robustness metrics for a given attack, grouped by group_cols:
      - AUC over param (trapezoidal)
      - slope from linear regression psnr ~ param
      - drop = psnr(min_param) - psnr(max_param)

    Returns a dataframe with one row per group.
    """
    require_columns(rob, ["disturb", "param", "psnr"], "robustness")
    sub = rob[rob["disturb"] == attack].copy()
    if sub.empty:
        return pd.DataFrame()

    sub = coerce_numeric(sub, ["param", "psnr"], "robustness")
    missing_cols = [c for c in group_cols if c not in sub.columns]
    if missing_cols:
        # If group cols missing, fall back to available subset
        group_cols = [c for c in group_cols if c in sub.columns]

    rows: List[Dict[str, Any]] = []
    for keys, g in sub.groupby(list(group_cols)) if group_cols else [((), sub)]:
        g = g.sort_values("param")
        x = g["param"].to_numpy(dtype=float)
        y = g["psnr"].to_numpy(dtype=float)
        if len(x) < 2:
            continue
        auc = float(np.trapz(y, x))
        # linear regression slope
        try:
            slope = float(stats.linregress(x, y).slope)
        except Exception:
            slope = float("nan")
        drop = float(y[0] - y[-1])

        rec: Dict[str, Any] = {}
        if group_cols:
            if not isinstance(keys, tuple):
                keys = (keys,)
            for col, val in zip(group_cols, keys):
                rec[col] = val
        rec.update(dict(attack=attack, auc=auc, slope=slope, drop=drop, n_points=int(len(x)),
                        min_param=float(x[0]), max_param=float(x[-1])))
        rows.append(rec)

    return pd.DataFrame(rows)

def generate_report(
    bundle: DataBundle,
    outdir: Path,
    tag: str,
    n_boot: int,
    seed: int,
    ideal_entropy: float,
    ideal_npcr: float,
    attack_for_superiority: str,
) -> Tuple[Path, Path]:
    """
    Produce:
      - analysis_report[_TAG].md
      - analysis_results[_TAG].json

    containing diagnostics + statistical comparisons.
    """
    sec = bundle.security.df.copy()
    ks = bundle.keysens.df.copy()
    run = bundle.runtime.df.copy() if bundle.runtime is not None else None
    rob = bundle.robustness.df.copy() if bundle.robustness is not None else None

    # Ensure canonical cols
    sec = canonicalize_columns(sec, "security")
    ks = canonicalize_columns(ks, "keysens")
    if run is not None:
        run = canonicalize_columns(run, "runtime")
    if rob is not None:
        rob = canonicalize_columns(rob, "robustness")

    # Coerce numeric
    sec = coerce_numeric(sec, [c for c in ["Entropy", "Corr_H"] if c in sec.columns], "security")
    ks = coerce_numeric(ks, ["keysens_npcr"], "keysens")
    if run is not None and "encrypt_ms" in run.columns:
        run = coerce_numeric(run, ["encrypt_ms"], "runtime")
    if rob is not None:
        rob = coerce_numeric(rob, [c for c in ["param", "psnr"] if c in rob.columns], "robustness")

    results: Dict[str, Any] = {
        "tag": tag,
        "sources": {
            "security": str(bundle.security.source_path),
            "security_kind": bundle.security.source_kind,
            "keysens": str(bundle.keysens.source_path),
            "keysens_kind": bundle.keysens.source_kind,
            "runtime": str(bundle.runtime.source_path) if bundle.runtime else None,
            "runtime_kind": bundle.runtime.source_kind if bundle.runtime else None,
            "robustness": str(bundle.robustness.source_path) if bundle.robustness else None,
            "robustness_kind": bundle.robustness.source_kind if bundle.robustness else None,
        },
        "diagnostics": bundle.diagnostics,
        "parameters": {
            "n_boot": n_boot,
            "seed": seed,
            "ideal_entropy": ideal_entropy,
            "ideal_npcr": ideal_npcr,
            "attack_for_superiority": attack_for_superiority,
        },
        "comparisons": {},
        "robustness_metrics": {},
    }

    comparisons: Dict[str, Any] = {}

    # Security metrics comparisons
    if "spe_mode" in sec.columns:
        if "Entropy" in sec.columns:
            comparisons["Entropy"] = compute_mode_comparison(sec, "Entropy", higher_is_better=True, n_boot=n_boot, seed=seed)
        if "Corr_H" in sec.columns:
            comparisons["Corr_H"] = compute_mode_comparison(sec, "Corr_H", higher_is_better=False, n_boot=n_boot, seed=seed)

    # NPCR comparison (overall)
    if "spe_mode" in ks.columns and "keysens_npcr" in ks.columns:
        comparisons["keysens_npcr"] = compute_mode_comparison(ks, "keysens_npcr", higher_is_better=True, n_boot=n_boot, seed=seed)

    # Runtime comparison (overall)
    if run is not None and "spe_mode" in run.columns and "encrypt_ms" in run.columns:
        comparisons["encrypt_ms"] = compute_mode_comparison(run, "encrypt_ms", higher_is_better=False, n_boot=n_boot, seed=seed)

    # Holm correction across Welch p-values (within this report scope)
    welch_pvals = {k: v.get("welch_t_p", float("nan")) for k, v in comparisons.items()}
    holm = holm_correction(welch_pvals)
    for k in comparisons:
        comparisons[k]["welch_t_p_holm"] = holm.get(k, float("nan"))

    results["comparisons"] = comparisons

    # Robustness metrics by attack
    if rob is not None and ("disturb" in rob.columns):
        attacks = list(rob["disturb"].dropna().unique())
        rob_out: Dict[str, Any] = {}
        for a in attacks:
            dfm = robustness_metrics(rob, attack=str(a), group_cols=[c for c in ["spe_mode", "key_kind"] if c in rob.columns])
            if dfm.empty:
                continue
            # Compare slopes/AUC/drop between modes if possible
            metrics = {}
            for metric, hib in [("auc", True), ("slope", True), ("drop", False)]:
                if "spe_mode" in dfm.columns and metric in dfm.columns:
                    metrics[metric] = compute_mode_comparison(dfm, metric, higher_is_better=hib, n_boot=n_boot, seed=seed)
            rob_out[str(a)] = {"table": dfm.to_dict(orient="records"), "comparisons": metrics}
        results["robustness_metrics"] = rob_out

    # Write JSON
    json_path = outdir / f"analysis_results{('_' + tag) if tag else ''}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Write Markdown report (concise but reproducible)
    md_path = outdir / f"analysis_report{('_' + tag) if tag else ''}.md"
    lines: List[str] = []
    lines.append("# Analysis Report")
    lines.append("")
    lines.append("## Data sources")
    lines.append("")
    for k, v in results["sources"].items():
        lines.append(f"- **{k}**: `{v}`")
    lines.append("")
    lines.append("## Diagnostics")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(results["diagnostics"], ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("## Mode comparisons (3px vs 4px)")
    lines.append("")
    if comparisons:
        for metric, comp in comparisons.items():
            lines.append(f"### {metric}")
            lines.append("")
            lines.append(f"- Higher is better: `{comp.get('higher_is_better')}`")
            lines.append(f"- Delta mean (4px-3px): `{comp.get('delta_mean')}`  (CI: {comp.get('delta_mean_ci')})")
            lines.append(f"- Delta median (4px-3px): `{comp.get('delta_median')}`  (CI: {comp.get('delta_median_ci')})")
            lines.append(f"- Welch t-test p: `{comp.get('welch_t_p')}`  (Holm adj: `{comp.get('welch_t_p_holm')}`)")
            lines.append(f"- Mann–Whitney p: `{comp.get('mannwhitney_p')}`")
            lines.append(f"- Cohen's d: `{comp.get('cohens_d')}`")
            lines.append(f"- Cliff's delta: `{comp.get('cliffs_delta')}`")
            lines.append("")
            lines.append("Descriptives:")
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(comp.get("groups", {}), ensure_ascii=False, indent=2))
            lines.append("```")
            lines.append("")
    else:
        lines.append("No comparable metrics were available (missing columns or modes).")
        lines.append("")

    # Robustness section
    lines.append("## Robustness metrics")
    lines.append("")
    rob_out = results.get("robustness_metrics", {})
    if rob_out:
        for a, payload in rob_out.items():
            lines.append(f"### Attack: {a}")
            lines.append("")
            lines.append(f"- Table rows: `{len(payload.get('table', []))}`")
            comps = payload.get("comparisons", {})
            if comps:
                lines.append("")
                lines.append("Comparisons:")
                for metric, comp in comps.items():
                    lines.append(f"- **{metric}**: delta_mean={comp.get('delta_mean')} (CI={comp.get('delta_mean_ci')}), p={comp.get('welch_t_p')} (Holm={comp.get('welch_t_p_holm')})")
            lines.append("")
    else:
        lines.append("robustness.csv not provided or no usable robustness metrics found.")
        lines.append("")

    # Environment capture (best effort)
    lines.append("## Environment")
    lines.append("")
    try:
        import sys
        import numpy
        import pandas
        lines.append(f"- Python: `{sys.version.split()[0]}`")
        lines.append(f"- numpy: `{numpy.__version__}`")
        lines.append(f"- pandas: `{pandas.__version__}`")
        lines.append(f"- seaborn: `{sns.__version__ if _HAS_SEABORN else 'not installed'}`")
        lines.append(f"- matplotlib: `{matplotlib.__version__}`")
    except Exception:
        pass
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")

    return md_path, json_path


def write_tables(bundle: DataBundle, outdir: Path) -> Path:
    """
    Export common summary tables to CSV under outdir/analysis_tables/.
    """
    tdir = outdir / "analysis_tables"
    tdir.mkdir(parents=True, exist_ok=True)

    # Security summary
    sec = bundle.security.df.copy()
    sec = canonicalize_columns(sec, "security")
    if "spe_mode" in sec.columns:
        for metric in ["Entropy", "Corr_H"]:
            if metric in sec.columns:
                tab = sec.groupby("spe_mode")[metric].agg(["count", "mean", "std", "min", "median", "max"]).reset_index()
                tab.to_csv(tdir / f"security_{metric}.csv", index=False)

    # Runtime summary
    if bundle.runtime is not None:
        run = canonicalize_columns(bundle.runtime.df.copy(), "runtime")
        if "spe_mode" in run.columns and "encrypt_ms" in run.columns:
            tab = run.groupby("spe_mode")["encrypt_ms"].agg(["count", "mean", "std", "min", "median", "max"]).reset_index()
            tab.to_csv(tdir / "runtime_encrypt_ms.csv", index=False)
        if "block_size" in run.columns and "encrypt_ms" in run.columns and "spe_mode" in run.columns:
            tab = run.groupby(["spe_mode", "block_size"])["encrypt_ms"].agg(["count", "mean", "std"]).reset_index()
            tab.to_csv(tdir / "runtime_by_block_size.csv", index=False)

    # NPCR summary
    ks = canonicalize_columns(bundle.keysens.df.copy(), "keysens")
    if "keysens_npcr" in ks.columns and "spe_mode" in ks.columns:
        tab = ks.groupby("spe_mode")["keysens_npcr"].agg(["count", "mean", "std", "min", "median", "max"]).reset_index()
        tab.to_csv(tdir / "keysens_npcr.csv", index=False)

    # Robustness summary
    if bundle.robustness is not None:
        rob = canonicalize_columns(bundle.robustness.df.copy(), "robustness")
        if all(c in rob.columns for c in ["spe_mode", "disturb", "param", "psnr"]):
            tab = rob.groupby(["spe_mode", "disturb", "param"])["psnr"].agg(["count", "mean", "std"]).reset_index()
            tab.to_csv(tdir / "robustness_psnr_by_param.csv", index=False)

    return tdir


# ----------------------------
# Main CLI
# ----------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Research-grade reproduction & verification pipeline")

    ap.add_argument("--data-dir", default=".", help="Directory containing CSV files")
    ap.add_argument("--outdir", default=".", help="Output directory")
    ap.add_argument("--tag", default="", help="Optional suffix appended to output filenames (e.g., GPT, Gemini)")

    ap.add_argument("--prefer-raw", type=int, default=1, help="1: prefer raw CSVs; 0: prefer *_mean.csv")
    ap.add_argument("--formats", default="png", help="Comma-separated figure formats, e.g., png or png,pdf")
    ap.add_argument("--dpi", type=int, default=300, help="Figure DPI")

    ap.add_argument("--ideal-entropy", type=float, default=DEFAULT_IDEAL_ENTROPY)
    ap.add_argument("--ideal-npcr", type=float, default=DEFAULT_IDEAL_NPCR)

    ap.add_argument("--logx", type=int, default=0, help="1: log-scale x-axis for time in cost-benefit scatter")

    ap.add_argument("--attacks", default="saltpepper,crop", help="Comma-separated attacks to plot in multimedia figure")
    ap.add_argument("--superiority-attack", default="saltpepper", help="Attack used in proof_of_4px_superiority")

    ap.add_argument("--n-boot", type=int, default=5000, help="Bootstrap iterations for CIs")
    ap.add_argument("--seed", type=int, default=0, help="Random seed")

    ap.add_argument("--no-report", action="store_true", help="Skip markdown/json report generation")
    ap.add_argument("--validate-only", action="store_true", help="Only validate inputs and export tables/report (no figures)")

    # Explicit file overrides (advanced)
    ap.add_argument("--security", default="", help="Explicit security CSV path (overrides data-dir lookup)")
    ap.add_argument("--runtime", default="", help="Explicit runtime CSV path (overrides data-dir lookup)")
    ap.add_argument("--keysens", default="", help="Explicit keysens CSV path (overrides data-dir lookup)")
    ap.add_argument("--robustness", default="", help="Explicit robustness CSV path (overrides data-dir lookup)")

    ap.add_argument("-v", "--verbose", action="count", default=0, help="Increase verbosity (-v, -vv)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    setup_logger(args.verbose)
    set_plot_style()

    data_dir = Path(args.data_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = args.tag.strip()

    prefer_raw = bool(args.prefer_raw)
    formats = [s.strip() for s in args.formats.split(",") if s.strip()]
    attacks = [s.strip() for s in args.attacks.split(",") if s.strip()]

    # Load required frames
    sec = load_with_fallback(
        data_dir=data_dir,
        raw_filename="security.csv",
        mean_filename="security_mean.csv",
        prefer_raw=prefer_raw,
        explicit_path=Path(args.security) if args.security else None,
        name="security",
    )
    ks = load_with_fallback(
        data_dir=data_dir,
        raw_filename="keysens.csv",
        mean_filename="keysens_mean.csv",
        prefer_raw=prefer_raw,
        explicit_path=Path(args.keysens) if args.keysens else None,
        name="keysens",
    )

    # Optional frames
    runtime: Optional[LoadedFrame] = None
    robustness: Optional[LoadedFrame] = None
    try:
        if args.runtime:
            runtime = LoadedFrame(df=canonicalize_columns(_read_csv(Path(args.runtime)), "runtime"),
                                  source_path=Path(args.runtime), source_kind="explicit")
        else:
            # Try load runtime.csv or runtime_mean.csv if exists; else keep None
            try:
                runtime = load_with_fallback(data_dir, "runtime.csv", "runtime_mean.csv", prefer_raw, None, "runtime")
            except FileNotFoundError:
                runtime = None
    except Exception as e:
        raise RuntimeError(f"[runtime] failed to load: {e}") from e

    try:
        if args.robustness:
            robustness = LoadedFrame(df=canonicalize_columns(_read_csv(Path(args.robustness)), "robustness"),
                                     source_path=Path(args.robustness), source_kind="explicit")
        else:
            try:
                robustness = load_with_fallback(data_dir, "robustness.csv", "robustness_mean.csv", prefer_raw, None, "robustness")
            except FileNotFoundError:
                robustness = None
    except Exception as e:
        raise RuntimeError(f"[robustness] failed to load: {e}") from e

    bundle = DataBundle(security=sec, keysens=ks, runtime=runtime, robustness=robustness)

    # Validate minimal required schema early
    require_columns(bundle.security.df, ["spe_mode", "Entropy"], "security")
    require_columns(bundle.keysens.df, ["keysens_npcr"], "keysens")

    # Export summary tables
    tables_dir = write_tables(bundle, outdir)
    logging.info("Wrote tables to %s", tables_dir)

    # Reports
    if not args.no_report:
        md_path, json_path = generate_report(
            bundle=bundle,
            outdir=outdir,
            tag=tag,
            n_boot=int(args.n_boot),
            seed=int(args.seed),
            ideal_entropy=float(args.ideal_entropy),
            ideal_npcr=float(args.ideal_npcr),
            attack_for_superiority=str(args.superiority_attack),
        )
        logging.info("Wrote report to %s", md_path)
        logging.info("Wrote json results to %s", json_path)

    if args.validate_only:
        print("Validation-only mode: finished.")
        return

    # Figures
    suffix = f"_{tag}" if tag else ""

    out_comprehensive = outdir / f"comprehensive_4px_proof{suffix}"
    out_multimedia = outdir / f"multimedia_security_analysis{suffix}"
    out_superiority = outdir / f"proof_of_4px_superiority{suffix}"
    out_pareto = outdir / f"pareto_frontier{suffix}"

    saved_paths: List[Path] = []
    saved_paths += build_figure_comprehensive(
        bundle=bundle,
        out_base=out_comprehensive,
        formats=formats,
        dpi=int(args.dpi),
        ideal_entropy=float(args.ideal_entropy),
        ideal_npcr=float(args.ideal_npcr),
        logx=bool(args.logx),
    )
    saved_paths += build_figure_multimedia(
        bundle=bundle,
        out_base=out_multimedia,
        formats=formats,
        dpi=int(args.dpi),
        ideal_entropy=float(args.ideal_entropy),
        ideal_npcr=float(args.ideal_npcr),
        attacks=attacks,
    )
    saved_paths += build_figure_superiority(
        bundle=bundle,
        out_base=out_superiority,
        formats=formats,
        dpi=int(args.dpi),
        ideal_entropy=float(args.ideal_entropy),
        attack=str(args.superiority_attack),
    )
    # Optional extra figure
    saved_paths += build_figure_pareto_frontier(
        bundle=bundle,
        out_base=out_pareto,
        formats=formats,
        dpi=int(args.dpi),
    )

    # Console summary
    print("Done. Generated files:")
    for p in saved_paths:
        print(f" - {p}")

    if not args.no_report:
        print(" - (report) analysis_report*.md")
        print(" - (report) analysis_results*.json")
        print(f" - (tables) {tables_dir}")


if __name__ == "__main__":
    main()
