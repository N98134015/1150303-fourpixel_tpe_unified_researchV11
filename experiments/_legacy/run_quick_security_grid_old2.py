#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Quick security grid runner.

This utility automates what you were doing manually:
run the same encryption (same master key, same block size, same image) over a
Cartesian product of key/perm schedulers (and optionally spe_mode 3px/4px), and
collect the four "quick" security indicators:

- Entropy
- Corr_H
- Corr_V
- Corr_D

Outputs
-------
Writes two files into --out-dir:

- quick_security_all.csv  (comma-separated)
- quick_security_all.txt  (tab-separated, easy to read / diff)

Both include a header row and 1 row per configuration.

Example
-------
python experiments/_legacy/run_quick_security_grid.py \
  --input images/astronaut.png \
  --out-dir out/single_test \
  --block-size 64 \
  --master-key-hex 84ba1bdd4dbfd1c3476aee4a6a4ebf1a941c2c0b1958f2025c7989eec36eaf31

This will evaluate:
  spe_mode  in {3px,4px}
  key_kind  in {logistic,cml,mcml}
  perm_kind in {logistic,cml,mcml,ijcml}
=> 2*3*4 = 24 rows (matching your quick_security_all.txt).

Notes
-----
- The encryption is executed on the grayscale version of the input image,
  consistent with the legacy plot_security_figures.py workflow.
- channel_mode is kept in the config for compatibility, but for grayscale it
  has no effect.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import pandas as pd

# Project imports
from fourpixel_tpe.io_utils import load_cipher_npz, imread_u8, cipher_preview_u8
from fourpixel_tpe.metrics import shannon_entropy_u8, pixel_correlation_u8, histogram_chi_square_u8
from fourpixel_tpe.tpe import TPEConfig, encrypt_image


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
# PROFESSOR FIX: 本地定義相關係數計算函式
# ==========================================
def pixel_correlation_u8(img, direction="h"):
    """
    替代外部庫的實作，計算相鄰像素相關性。
    支援 direction: 'h' (水平), 'v' (垂直), 'd' (對角)
    """
    img = img.astype(float)
    
    if direction == 'h': # Horizontal: (x, y) vs (x, y+1)
        x = img[:, :-1].flatten()
        y = img[:, 1:].flatten()
    elif direction == 'v': # Vertical: (x+1, y) vs (x, y)
        x = img[:-1, :].flatten()
        y = img[1:, :].flatten()
    elif direction == 'd': # Diagonal: (x+1, y+1) vs (x, y)
        x = img[:-1, :-1].flatten()
        y = img[1:, 1:].flatten()
    else:
        return 0.0

    # 使用 Numpy 計算相關係數 [0,1]
    if len(x) == 0: return 0.0
    return float(np.corrcoef(x, y)[0, 1])
# ==========================================

def _eval_one(
    img_gray_u8,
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
        #burnin=burnin,
    )

    cipher = encrypt_image(img_gray_u8, cfg)
    cipher_u8 = cipher_preview_u8(cipher, spe_mode=spe_mode)

    ent = float(shannon_entropy_u8(cipher_u8))
    ch = float(pixel_correlation_u8(cipher_u8, direction="h"))
    cv = float(pixel_correlation_u8(cipher_u8, direction="v"))
    cd = float(pixel_correlation_u8(cipher_u8, direction="d"))
    chi2, pval = histogram_chi_square_u8(cipher_u8)

    return {
        "px_type": spe_mode,
        "key_kind": key_kind,
        "perm_kind": perm_kind,
        "full_name": f"{spe_mode}_{key_kind}_{perm_kind}",
        "Entropy": ent,
        "Corr_H": ch,
        "Corr_V": cv,
        "Corr_D": cd,
        "hist_chi_square": float(chi2),
        "hist_chi_pvalue": float(pval),
    }

# ==========================================
# PROFESSOR FIX: Missing Import & Functions
# ==========================================
import numpy as np
from PIL import Image

def load_image_rgb(path):
    """
    讀取影像並強制轉換為 RGB 格式的 Numpy Array。
    這能避免讀入 RGBA (4通道) 或 Grayscale (1通道) 導致後續矩陣運算維度錯誤。
    """
    try:
        # 使用 PIL 讀取
        img = Image.open(path)
        # 強制轉為 RGB (丟棄 Alpha 通道，或將灰階轉為 3 通道)
        img_rgb = img.convert('RGB')
        # 轉為 Numpy Array 供演算法處理
        return np.array(img_rgb)
    except Exception as e:
        print(f"[Error] 無法讀取影像: {path}")
        raise e

def to_grayscale(img_arr):
    """
    將 RGB Numpy Array 轉換為灰階 (Grayscale)。
    """
    # 如果已經是 PIL Image，直接轉
    if isinstance(img_arr, Image.Image):
        return np.array(img_arr.convert('L'))
    
    # 如果是 Numpy Array，先轉回 PIL 再轉 Grayscale (最穩健的做法)
    # 當然也可以用公式 Y = 0.299R + 0.587G + 0.114B，但用 PIL 處理相容性較好
    return np.array(Image.fromarray(img_arr).convert('L'))
# ==========================================

def main() -> None:
    args = _parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load & convert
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

    # Stable ordering for readability
    df = df.sort_values(by=["px_type", "key_kind", "perm_kind"], kind="stable").reset_index(drop=True)

    csv_path = out_dir / "quick_security_all.csv"
    txt_path = out_dir / "quick_security_all.txt"

    df.to_csv(csv_path, index=False)
    df.to_csv(txt_path, index=False, sep="\t")

    # Console preview
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", 50)
    print(df)
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {txt_path}")


if __name__ == "__main__":
    main()
