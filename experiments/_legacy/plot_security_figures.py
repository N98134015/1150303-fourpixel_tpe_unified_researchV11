"""experiments/_legacy/plot_security_figures.py

Security figure generator (V2 simplified edition).

Two usage patterns are supported:

(A) Grid output mode (recommended)
    - Input is an experiment output directory containing `security_mean.csv`.
    - The script creates summary plots of entropy/correlation/histogram tests.

    python experiments/plot_all_figures.py security --grid-dir out/grid_astronaut --out-dir out/fig_security

(B) Single-image mode (quick sanity check)
    - Encrypt one image with a single config and output histogram / ciphertext preview.

    python experiments/plot_all_figures.py security --input images/astronaut.png --out-dir out/fig_security \
        --spe-mode 4px --block-size 16 --key-kind mcml --perm-kind ijcml --master-key-hex 00...

The goal is not to replace a full plotting notebook, but to provide a robust,
scriptable way to regenerate the essential paper figures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from fourpixel_tpe.io_utils import imread_u8, imwrite_u8, cipher_preview_u8
from fourpixel_tpe.tpe import TPEConfig, encrypt_image
from fourpixel_tpe.metrics import (
    shannon_entropy_u8,
    pixel_correlation_u8,
    histogram_chi_square_u8,
    histogram_chi_square_bytes,
    chi_square_gof_extras,
    plain_cipher_hist_distance_u8,
)


# -----------------------------
# Caption helpers (factored)
# -----------------------------

_CAPTION_MAP = {
    # Legacy GOF on cipher preview (uint8; RGB->gray mean; 256 bins)
    "hist_chi_square": "Cipher preview gray histogram: uniform χ² GOF statistic (256 bins, df=255)",
    "hist_chi_pvalue": "Cipher preview gray histogram: uniform χ² GOF p-value (legacy; may underflow to 0)",
    "hist_chi_reduced": "Cipher preview gray histogram: reduced χ² (= χ²/255) for uniform GOF",
    "hist_chi_log10_p": "Cipher preview gray histogram: log10(p) for uniform χ² GOF (stable via logsf)",
    "hist_chi_neglog10_p": "Cipher preview gray histogram: -log10(p) for uniform χ² GOF (stable via logsf)",

    # Byte-stream GOF on raw cipher
    "hist_byte_chi_square": "Raw cipher byte-stream: uniform χ² GOF statistic (256 bins, df=255)",
    "hist_byte_chi_pvalue": "Raw cipher byte-stream: uniform χ² GOF p-value (legacy; may underflow to 0)",
    "hist_byte_reduced": "Raw cipher byte-stream: reduced χ² (= χ²/255) for uniform GOF",
    "hist_byte_log10_p": "Raw cipher byte-stream: log10(p) for uniform χ² GOF (stable via logsf)",
    "hist_byte_neglog10_p": "Raw cipher byte-stream: -log10(p) for uniform χ² GOF (stable via logsf)",

    # Plain-vs-cipher histogram distances
    "plain_cipher_chi2_dist": "Plain vs cipher preview gray histogram: χ² distance (0.5·Σ (p−q)^2/(p+q))",
    "plain_cipher_tv": "Plain vs cipher preview gray histogram: total variation distance (0.5·Σ|p−q|)",
    "plain_cipher_js_div": "Plain vs cipher preview gray histogram: Jensen–Shannon divergence (bits)",
}


def _title_for_col(col: str, *, suffix: str) -> str:
    base = _CAPTION_MAP.get(col, col)
    return f"{base} ({suffix})"



def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _plot_hist(img_u8: np.ndarray, out_path: Path, title: str) -> None:
    plt.figure()
    if img_u8.ndim == 3 and img_u8.shape[2] == 3:
        gray = np.round(img_u8.mean(axis=2)).astype(np.uint8)
    else:
        gray = img_u8
    plt.hist(gray.reshape(-1), bins=256, range=(0, 255))
    plt.title(title)
    plt.xlabel("pixel value")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _plot_security_mean(df: pd.DataFrame, out_dir: Path) -> None:
    # Basic bar plots for a compact overview
    candidates = [
        # Core paper metrics
        "Entropy",
        "Corr_H", "Corr_V", "Corr_D",

        # Plain-vs-cipher histogram distances (distribution shift)
        "plain_cipher_chi2_dist",
        "plain_cipher_js_div",
        "plain_cipher_tv",

        # Cipher preview uniform χ² GOF
        "hist_chi_square",
        "hist_chi_reduced",
        "hist_chi_neglog10_p",
        "hist_chi_pvalue",

        # Raw cipher byte-stream uniform χ² GOF
        "hist_byte_chi_square",
        "hist_byte_reduced",
        "hist_byte_neglog10_p",
        "hist_byte_chi_pvalue",

        # Other (plain vs cipher preview)
        "disrupt_ssim",
    ]
    cols = [c for c in candidates if c in df.columns]
    if not cols:
        return
    df = df.copy()
    df["label"] = df.apply(lambda r: f"{r['spe_mode']}-b{int(r['block_size'])}-{r['key_kind']}/{r['perm_kind']}", axis=1)

    for c in cols:
        y = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if y.isna().all():
            continue
        plt.figure(figsize=(max(8, 0.25 * len(df)), 4))
        plt.bar(df["label"], y)
        plt.xticks(rotation=90, fontsize=7)
        plt.ylabel(c)
        plt.title(_title_for_col(c, suffix="mean"))
        plt.tight_layout()
        plt.savefig(out_dir / f"security_mean_{c}.png", dpi=200)
        plt.close()


def _plot_security_from_raw(raw: pd.DataFrame, out_dir: Path) -> None:
    """Aggregate raw rows into mean/std and plot with error bars."""
    if raw.empty:
        return

    group_cols = ["spe_mode", "block_size", "key_kind", "perm_kind"]
    gcols = [c for c in group_cols if c in raw.columns]
    if not gcols:
        return

    # Exclude group columns to avoid reset_index collisions (e.g., block_size is numeric).
    num_cols = [c for c in raw.select_dtypes(include=[np.number]).columns.tolist() if c not in gcols]
    if not num_cols:
        return

    mean_df = raw.groupby(gcols, dropna=False)[num_cols].mean().reset_index()
    std_df = raw.groupby(gcols, dropna=False)[num_cols].std(ddof=1).reset_index()

    mean_df["label"] = mean_df.apply(
        lambda r: f"{r['spe_mode']}-b{int(r['block_size'])}-{r['key_kind']}/{r['perm_kind']}", axis=1
    )

    candidates = [
        "Entropy",
        "Corr_H", "Corr_V", "Corr_D",

        "plain_cipher_chi2_dist",
        "plain_cipher_js_div",
        "plain_cipher_tv",

        "hist_chi_square",
        "hist_chi_reduced",
        "hist_chi_neglog10_p",
        "hist_chi_pvalue",

        "hist_byte_chi_square",
        "hist_byte_reduced",
        "hist_byte_neglog10_p",
        "hist_byte_chi_pvalue",

        "disrupt_ssim",
    ]
    cols = [c for c in candidates if c in mean_df.columns]
    if not cols:
        return

    for c in cols:
        y = pd.to_numeric(mean_df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if y.isna().all():
            continue
        yerr = (
            pd.to_numeric(std_df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).values
            if c in std_df.columns
            else None
        )
        plt.figure(figsize=(max(8, 0.25 * len(mean_df)), 4))
        plt.bar(mean_df["label"], y, yerr=yerr, capsize=3)
        plt.xticks(rotation=90, fontsize=7)
        plt.ylabel(c)
        plt.title(_title_for_col(c, suffix="raw mean ± std"))
        plt.tight_layout()
        plt.savefig(out_dir / f"security_raw_{c}.png", dpi=200)
        plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-dir", default=None, help="dir containing security_mean.csv")
    ap.add_argument("--input", default=None, help="single image path (quick mode)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefer-raw", action="store_true", help="grid mode: use raw security.csv when available")
    ap.add_argument("--compare-raw-mean", action="store_true", help="grid mode: output both raw/mean into subfolders")

    # single-image config
    ap.add_argument("--spe-mode", choices=["3px", "4px"], default="4px")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--key-kind", choices=["logistic", "cml", "mcml", "chacha20"], default="mcml")
    ap.add_argument("--perm-kind", choices=["logistic", "cml", "mcml", "ijcml", "chacha20"], default="ijcml")
    ap.add_argument("--key-mode", choices=["fixed", "continuous", "per_block"], default="continuous")
    ap.add_argument("--perm-seed-mode", choices=["fixed", "continuous", "per_block"], default="continuous")
    ap.add_argument("--channel-mode", choices=["shared", "per_channel"], default="shared")
    ap.add_argument("--master-key-hex", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)

    # (A) grid mode
    if args.grid_dir:
        grid_dir = Path(args.grid_dir)
        mean_path = grid_dir / "security_mean.csv"
        raw_path = grid_dir / "security.csv"

        df_mean = pd.read_csv(mean_path) if mean_path.exists() else pd.DataFrame()
        df_raw = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()

        if args.compare_raw_mean:
            out_mean = out_dir / "mean"
            out_raw = out_dir / "raw"
            if df_mean.empty and df_raw.empty:
                raise SystemExit("Missing both security_mean.csv and security.csv")
            if not df_mean.empty:
                _plot_security_mean(df_mean, out_mean)
            if not df_raw.empty:
                _plot_security_from_raw(df_raw, out_raw)
            print(f"Wrote security summary plots to: {out_dir}")
            return

        # single mode
        if args.prefer_raw and not df_raw.empty:
            _plot_security_from_raw(df_raw, out_dir)
        else:
            if df_mean.empty and not df_raw.empty:
                _plot_security_from_raw(df_raw, out_dir)
            elif df_mean.empty:
                raise SystemExit(f"Missing: {mean_path}")
            else:
                _plot_security_mean(df_mean, out_dir)

        print(f"Wrote security summary plots to: {out_dir}")
        return

    # (B) single-image quick mode
    if not args.input:
        raise SystemExit("Provide either --grid-dir or --input")

    if not args.master_key_hex:
        raise SystemExit("--master-key-hex is required for --input mode")

    img = imread_u8(args.input)
    image_id = Path(args.input).stem
    cfg = TPEConfig(
        spe_mode=args.spe_mode,
        block_size=int(args.block_size),
        key_schedule_kind=args.key_kind,
        key_schedule_cfg={
            "kind": args.key_kind,
            "master_key_hex": args.master_key_hex,
            "image_id": image_id,
            "mode": args.key_mode,
        },
        perm_kind=args.perm_kind,
        perm_cfg={
            "kind": args.perm_kind,
            "master_key_hex": args.master_key_hex,
            "image_id": image_id,
            "seed_mode": args.perm_seed_mode,
        },
        channel_mode=args.channel_mode,
    )

    cipher = encrypt_image(img, cfg)
    prev = cipher_preview_u8(cipher, spe_mode=cfg.spe_mode)

    imwrite_u8(out_dir / "cipher_preview.png", prev)
    # Legacy: cipher preview histogram + uniform χ² GOF
    chi2, pval = histogram_chi_square_u8(prev)
    H, W = prev.shape[:2]
    chi_ex = chi_square_gof_extras(chi2, df=255, n=float(H * W), prefix="hist_chi")
    neglog10p = chi_ex.get("hist_chi_neglog10_p", float("nan"))
    reduced = chi_ex.get("hist_chi_reduced", float("nan"))

    _plot_hist(
        prev,
        out_dir / "cipher_hist.png",
        title=(
            "Cipher preview gray histogram (uint8; RGB->gray mean; 256 bins)\n"
            f"uniform χ² GOF: chi2={chi2:.2f}, reduced={reduced:.2f}, -log10(p)={neglog10p:.2f}"
        ),
    )
    
    ent = shannon_entropy_u8(prev)
    corr = pixel_correlation_u8(prev, n_samples=5000, seed=0)
    # Byte-level uniform GOF on raw cipher stream
    b_chi2, b_pval, b_df, b_n = histogram_chi_square_bytes(cipher)
    b_ex = chi_square_gof_extras(b_chi2, df=b_df, n=b_n, prefix="hist_byte")

    # Plain vs cipher histogram distances
    dist_ex = plain_cipher_hist_distance_u8(img, prev, prefix="plain_cipher")

    lines = []
    lines.append(f"Entropy={ent:.6f}")
    lines.append(f"Corr_H={corr['H']:.6f}")
    lines.append(f"Corr_V={corr['V']:.6f}")
    lines.append(f"Corr_D={corr['D']:.6f}")
    lines.append("")
    lines.append("[uniform chi-square GOF on cipher preview gray histogram]")
    lines.append(f"hist_chi_square={chi2:.6f}")
    lines.append(f"hist_chi_pvalue(legacy)={pval:.6g}")
    for k in ["hist_chi_df", "hist_chi_n", "hist_chi_reduced", "hist_chi_log10_p", "hist_chi_neglog10_p"]:
        if k in chi_ex:
            lines.append(f"{k}={chi_ex[k]:.6g}")
    lines.append("")
    lines.append("[byte-level uniform chi-square GOF on raw cipher byte-stream]")
    lines.append(f"hist_byte_chi_square={b_chi2:.6f}")
    lines.append(f"hist_byte_chi_pvalue(legacy)={b_pval:.6g}")
    for k in ["hist_byte_df", "hist_byte_n", "hist_byte_reduced", "hist_byte_log10_p", "hist_byte_neglog10_p"]:
        if k in b_ex:
            lines.append(f"{k}={b_ex[k]:.6g}")
    lines.append("")
    lines.append("[plain vs cipher preview histogram distances]")
    for k in ["plain_cipher_chi2_dist", "plain_cipher_tv", "plain_cipher_js_div"]:
        if k in dist_ex:
            lines.append(f"{k}={dist_ex[k]:.6g}")
    lines.append("")
    lines.append(
        "NOTE: χ² GOF is computed against uniform over 256 bins on cipher preview (uint8; RGB->gray mean)."
    )

    (out_dir / "quick_security.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote quick security figures to: {out_dir}")


if __name__ == "__main__":
    main()
