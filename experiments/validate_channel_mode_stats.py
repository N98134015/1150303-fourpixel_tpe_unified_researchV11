"""Validate shared vs per_channel channel statistics.

Outputs:
- RGB cross-channel correlation matrix
- RGB pairwise mutual information matrix
- Cipher scatter plots (RG/RB/GB)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from fourpixel_tpe.io_utils import cipher_preview_u8
from fourpixel_tpe.tpe import TPEConfig, encrypt_image


def load_rgb_u8(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def corr_matrix_rgb(img: np.ndarray) -> np.ndarray:
    flat = img.reshape(-1, 3).astype(np.float64)
    return np.corrcoef(flat, rowvar=False)


def _mutual_information_2d(x: np.ndarray, y: np.ndarray, bins: int = 64) -> float:
    hist2d, _, _ = np.histogram2d(x, y, bins=bins, range=[[0, 255], [0, 255]])
    pxy = hist2d / np.maximum(hist2d.sum(), 1.0)
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0
    mi = np.sum(pxy[nz] * np.log2(pxy[nz] / (px @ py)[nz]))
    return float(mi)


def mi_matrix_rgb(img: np.ndarray, bins: int = 64) -> np.ndarray:
    flat = img.reshape(-1, 3).astype(np.float64)
    mi = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            if i == j:
                mi[i, j] = _mutual_information_2d(flat[:, i], flat[:, j], bins=bins)
            elif i < j:
                v = _mutual_information_2d(flat[:, i], flat[:, j], bins=bins)
                mi[i, j] = v
                mi[j, i] = v
    return mi


def build_cfg(mode: str, block_size: int, key_hex: str, image_id: str) -> TPEConfig:
    return TPEConfig(
        spe_mode="4px",
        block_size=block_size,
        key_schedule_kind="logistic",
        key_schedule_cfg={
            "kind": "logistic",
            "master_key_hex": key_hex,
            "image_id": image_id,
            "mode": "continuous",
        },
        perm_kind="logistic",
        perm_cfg={
            "kind": "logistic",
            "master_key_hex": key_hex,
            "image_id": image_id,
            "seed_mode": "continuous",
        },
        channel_mode=mode,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("out/validate_channel_mode"))
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--master-key-hex", required=True)
    ap.add_argument("--image-id", default="channel_mode_eval")
    ap.add_argument("--scatter-samples", type=int, default=20000)
    ap.add_argument("--mi-bins", type=int, default=64)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    img = load_rgb_u8(args.input)
    rng = np.random.default_rng(0)

    report: dict[str, dict[str, list[list[float]]]] = {}
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), dpi=180)
    pairs = [(0, 1, "R-G"), (0, 2, "R-B"), (1, 2, "G-B")]

    for row_idx, mode in enumerate(["shared", "per_channel"]):
        cfg = build_cfg(mode, args.block_size, args.master_key_hex, args.image_id)
        cipher = encrypt_image(img, cfg)
        preview = cipher_preview_u8(cipher, spe_mode="4px")

        corr = corr_matrix_rgb(preview)
        mi = mi_matrix_rgb(preview, bins=args.mi_bins)
        report[mode] = {
            "corr_matrix": corr.tolist(),
            "mi_matrix": mi.tolist(),
        }

        flat = preview.reshape(-1, 3)
        take = min(args.scatter_samples, flat.shape[0])
        idx = rng.choice(flat.shape[0], size=take, replace=False)
        samp = flat[idx]

        for col_idx, (c0, c1, lbl) in enumerate(pairs):
            ax = axes[row_idx, col_idx]
            ax.scatter(samp[:, c0], samp[:, c1], s=2, alpha=0.15)
            ax.set_xlim(0, 255)
            ax.set_ylim(0, 255)
            ax.set_title(f"{mode} | {lbl}")
            ax.set_xlabel(lbl.split("-")[0])
            ax.set_ylabel(lbl.split("-")[1])

    plt.tight_layout()
    scatter_path = args.out_dir / "channel_scatter_shared_vs_per_channel.png"
    plt.savefig(scatter_path)
    plt.close(fig)

    with (args.out_dir / "channel_mode_stats.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[saved] {scatter_path}")
    print(f"[saved] {args.out_dir / 'channel_mode_stats.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
