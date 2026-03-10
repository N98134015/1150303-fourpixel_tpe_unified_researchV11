#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Quick security grid runner.

This utility automates what you were doing manually:
run the same encryption (same master key, same block size, same image) over a
Cartesian product of key/perm schedulers (and optionally spe_mode 3px/4px), and
collect the four "quick" security indicators:

- Entropy
- Corr_H (0°)
- Corr_V (90°)
- Corr_D (135°)

Outputs
-------
Writes two files into --out-dir:

- quick_security_all.csv  (comma-separated)
- quick_security_all.txt  (tab-separated, easy to read / diff)

Both include a header row and 1 row per configuration.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image

# Project imports
from fourpixel_tpe.io_utils import cipher_preview_u8
from fourpixel_tpe.metrics import shannon_entropy_u8, histogram_chi_square_u8


# ==========================================
# 正確的三方向像素相關係數計算（學術標準）
# ==========================================
def pixel_correlation_u8(img: np.ndarray, direction: str = "h") -> float:
    """
    計算灰階影像在指定方向上的相鄰像素皮爾森相關係數。
    支援三種學術標準方向：
        h  → Horizontal (0°)
        v  → Vertical   (90°)
        d  → Diagonal   (135°，最常用右下對角)
    """
    if img.ndim != 2:
        raise ValueError("Input image must be 2D grayscale (H, W)")

    img = img.astype(np.float64)  # 避免 uint8 溢位

    if direction == "h":           # 水平：(i,j) vs (i, j+1)
        x = img[:, :-1].ravel()
        y = img[:, 1:].ravel()
    elif direction == "v":         # 垂直：(i,j) vs (i+1, j)
        x = img[:-1, :].ravel()
        y = img[1:, :].ravel()
    elif direction == "d":         # 對角線 135°：(i,j) vs (i+1, j+1)
        x = img[:-1, :-1].ravel()
        y = img[1:, 1:].ravel()
    else:
        raise ValueError(f"direction must be 'h', 'v' or 'd'. Got: {direction}")

    if len(x) < 2:
        return 0.0

    return float(np.corrcoef(x, y)[0, 1])


# ==========================================
# 影像載入與轉灰階（保持你原本的 PROFESSOR FIX）
# ==========================================
def load_image_rgb(path: str) -> np.ndarray:
    """讀取影像並強制轉為 RGB 格式的 Numpy Array"""
    try:
        img = Image.open(path)
        img_rgb = img.convert('RGB')
        return np.array(img_rgb)
    except Exception as e:
        print(f"[Error] 無法讀取影像: {path}")
        raise e


def to_grayscale(img_arr: np.ndarray) -> np.ndarray:
    """將 RGB Numpy Array 轉換為灰階"""
    if isinstance(img_arr, Image.Image):
        return np.array(img_arr.convert('L'))
    return np.array(Image.fromarray(img_arr).convert('L'))


# ==========================================
# 參數解析
# ==========================================
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run quick security metrics over a (spe_mode, key_kind, perm_kind) grid")

    p.add_argument("--input", required=True, help="Input image path (e.g., images/astronaut.png)")
    p.add_argument("--out-dir", required=True, help="Output directory")

    p.add_argument(
        "--spe-modes",
        nargs="+",
        default=["3px", "4px"],
        choices=["3px", "4px"],
        help="Which SPE modes to evaluate (default: 3px 4px)",
    )

    p.add_argument("--block-size", type=int, default=64, help="Block size (default: 64)")

    p.add_argument(
        "--key-kinds",
        nargs="+",
        default=["logistic", "cml", "mcml"],
        choices=["logistic", "cml", "mcml"],
        help="Key schedule kinds to evaluate (default: logistic cml mcml)",
    )

    p.add_argument(
        "--perm-kinds",
        nargs="+",
        default=["logistic", "cml", "mcml", "ijcml"],
        choices=["logistic", "cml", "mcml", "ijcml"],
        help="Permutation kinds to evaluate (default: logistic cml mcml ijcml)",
    )

    p.add_argument(
        "--key-mode",
        default="continuous",
        choices=["continuous", "block"],
        help="Key schedule mode (default: continuous)",
    )

    p.add_argument(
        "--perm-seed-mode",
        default="continuous",
        choices=["continuous", "block"],
        help="Permutation seed mode (default: continuous)",
    )

    p.add_argument(
        "--channel-mode",
        default="per_channel",
        choices=["shared", "per_channel"],
        help="Channel mode (kept for compatibility; grayscale encryption ignores it) (default: per_channel)",
    )

    p.add_argument(
        "--master-key-hex",
        required=True,
        help="Master key (hex string)",
    )

    p.add_argument(
        "--burnin",
        type=int,
        default=100,
        help="Chaotic map burn-in steps (default: 100)",
    )

    p.add_argument(
        "--image-id",
        default="single",
        help="Image id string fed into key/perm derivation (default: single)",
    )

    return p.parse_args()


# ==========================================
# 單次評估
# ==========================================
def _eval_one(
    img_gray_u8: np.ndarray,
    *,
    spe_mode: str,
    block_size: int,
    key_kind: str,
    perm_kind: str,
    key_mode: str,
    perm_seed_mode: str,
    channel_mode: str,
    master_key_hex: str,
    burnin: int,
    image_id: str,
) -> Dict[str, object]:
    from fourpixel_tpe.tpe import TPEConfig, encrypt_image   # 延遲 import 避免循環

    cfg = TPEConfig(
        spe_mode=spe_mode,
        block_size=block_size,
        key_schedule_kind=key_kind,
        key_schedule_cfg={
            "master_key_hex": master_key_hex,
            "image_id": image_id,
            "mode": key_mode,
        },
        perm_kind=perm_kind,
        perm_cfg={
            "master_key_hex": master_key_hex,
            "image_id": image_id,
            "seed_mode": perm_seed_mode,
        },
        channel_mode=channel_mode,
        # burnin=burnin,   # 如需開啟請取消註解
    )

    cipher = encrypt_image(img_gray_u8, cfg)
    cipher_u8 = cipher_preview_u8(cipher, spe_mode=spe_mode)

    ent = float(shannon_entropy_u8(cipher_u8))
    corr_h = pixel_correlation_u8(cipher_u8, direction="h")
    corr_v = pixel_correlation_u8(cipher_u8, direction="v")
    corr_d = pixel_correlation_u8(cipher_u8, direction="d")
    chi2, pval = histogram_chi_square_u8(cipher_u8)

    return {
        "px_type": spe_mode,
        "key_kind": key_kind,
        "perm_kind": perm_kind,
        "full_name": f"{spe_mode}_{key_kind}_{perm_kind}",
        "Entropy": ent,
        "Corr_H": corr_h,
        "Corr_V": corr_v,
        "Corr_D": corr_d,
        "hist_chi_square": float(chi2),
        "hist_chi_pvalue": float(pval),
    }


# ==========================================
# 主程式
# ==========================================
def main() -> None:
    args = _parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load & convert to grayscale
    img_rgb = load_image_rgb(str(in_path))
    img_gray_u8 = to_grayscale(img_rgb)

    rows: List[Dict[str, object]] = []

    for spe_mode in args.spe_modes:
        for key_kind in args.key_kinds:
            for perm_kind in args.perm_kinds:
                rows.append(
                    _eval_one(
                        img_gray_u8,
                        spe_mode=spe_mode,
                        block_size=args.block_size,
                        key_kind=key_kind,
                        perm_kind=perm_kind,
                        key_mode=args.key_mode,
                        perm_seed_mode=args.perm_seed_mode,
                        channel_mode=args.channel_mode,
                        master_key_hex=args.master_key_hex,
                        burnin=args.burnin,
                        image_id=args.image_id,
                    )
                )

    df = pd.DataFrame(rows)
    df = df.sort_values(by=["px_type", "key_kind", "perm_kind"], kind="stable").reset_index(drop=True)

    csv_path = out_dir / "quick_security_all.csv"
    txt_path = out_dir / "quick_security_all.txt"

    df.to_csv(csv_path, index=False)
    df.to_csv(txt_path, index=False, sep="\t")

    # Console preview
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", 50)
    print(df)
    print(f"\n✅ Saved: {csv_path}")
    print(f"✅ Saved: {txt_path}")


if __name__ == "__main__":
    main()