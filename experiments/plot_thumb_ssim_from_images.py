"""Plot thumbnail-SSIM style curves directly from existing images.

Use case
--------
You already have:
  - original image (plaintext)
  - several decrypted images (or any images you want to compare)

This script computes:
  1) Full-resolution exact match / PSNR / SSIM
  2) Block-average thumbnail SSIM as a function of block_size (like thumbnail_thumb_ssim.png)

Example (Windows / PowerShell):
  python plot_thumb_ssim_from_images.py \
    --orig images/cat_only.png \
    --comp out/3px_logistic_dec_cat_only.png=3px_logistic \
    --comp out/3px_mcml_dec_cat_only.png=3px_mcml \
    --comp out/4px_logistic_dec_cat_only.png=4px_logistic \
    --comp out/4px_mcml_dec_cat_only.png=4px_mcml \
    --block-sizes 8 16 32 64 \
    --out thumb_ssim_from_existing.png

Notes
-----
- If the decrypted images are perfectly identical to the original, you should see:
    exact_match=True, PSNR=inf, SSIM=1.0
  and the thumbnail-SSIM curves will be exactly 1.0 for all block sizes.
- If `--comp path=label` points to a missing file and `label` is
  `shared` or `per_channel`, this script auto-generates the comparison
  image as a channel-mode cipher preview and saves it to `path`.

Dependencies: pillow, numpy, matplotlib, scikit-image
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import List, Tuple

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as structural_similarity


def load_u8_rgb(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return arr


RESAMPLER_MAP = {
    "box": Image.Resampling.BOX,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


def mse_u8(a: np.ndarray, b: np.ndarray) -> float:
    a16 = a.astype(np.int16)
    b16 = b.astype(np.int16)
    diff = a16 - b16
    return float(np.mean(diff * diff))


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = mse_u8(a, b)
    if mse == 0.0:
        return float("inf")
    return 10.0 * float(np.log10((255.0 * 255.0) / mse))


def ssim_u8(a: np.ndarray, b: np.ndarray) -> float:
    if a.ndim == 2:
        return float(structural_similarity(a, b, data_range=255))
    # RGB: average channel SSIM
    s = []
    for c in range(a.shape[-1]):
        s.append(structural_similarity(a[..., c], b[..., c], data_range=255))
    return float(np.mean(s))


def thumbnail_from_blocks(img: np.ndarray, block: int) -> np.ndarray:
    """Block-average thumbnail (same idea as tpe.thumbnail_from_blocks).

    Returns a uint8 image where each block is filled with the rounded mean of that block.
    """
    if block <= 0:
        raise ValueError("block must be positive")

    h, w = img.shape[:2]
    hh = (h // block) * block
    ww = (w // block) * block

    if hh == 0 or ww == 0:
        raise ValueError(f"block={block} too large for image {h}x{w}")

    img_crop = img[:hh, :ww]

    out = np.empty_like(img_crop, dtype=np.uint8)

    if img_crop.ndim == 2:
        for y in range(0, hh, block):
            for x in range(0, ww, block):
                m = float(np.mean(img_crop[y : y + block, x : x + block], dtype=np.float64))
                v = int(np.clip(np.round(m), 0, 255))
                out[y : y + block, x : x + block] = v
        return out

    # RGB
    for y in range(0, hh, block):
        for x in range(0, ww, block):
            blk = img_crop[y : y + block, x : x + block, :].astype(np.float64)
            m = np.mean(blk, axis=(0, 1))  # (3,)
            v = np.clip(np.round(m), 0, 255).astype(np.uint8)
            out[y : y + block, x : x + block, :] = v

    return out


def resize_with_resampler(img: np.ndarray, scale: float, resampler_name: str) -> np.ndarray:
    if scale <= 0.0:
        raise ValueError("scale must be > 0")
    if resampler_name not in RESAMPLER_MAP:
        raise ValueError(f"unknown resampler: {resampler_name}")
    h, w = img.shape[:2]
    tw = max(1, int(round(w * float(scale))))
    th = max(1, int(round(h * float(scale))))
    pil = Image.fromarray(img, mode="RGB")
    out = pil.resize((tw, th), resample=RESAMPLER_MAP[resampler_name])
    return np.asarray(out, dtype=np.uint8)


@dataclass
class CompItem:
    path: Path
    label: str


def parse_comp(item: str) -> CompItem:
    # format: path=label
    if "=" not in item:
        raise argparse.ArgumentTypeError("--comp must be like path=label")
    p, lbl = item.split("=", 1)
    p = Path(p)
    lbl = lbl.strip()
    if not lbl:
        raise argparse.ArgumentTypeError("label cannot be empty")
    return CompItem(path=p, label=lbl)


def _import_tpe_modules():
    """Lazy import to avoid requiring PYTHONPATH when auto-generation is unused."""
    try:
        from fourpixel_tpe.io_utils import cipher_preview_u8  # type: ignore
        from fourpixel_tpe.tpe import TPEConfig, encrypt_image  # type: ignore
        return TPEConfig, encrypt_image, cipher_preview_u8
    except Exception:
        repo_root = Path(__file__).resolve().parents[1]
        src_path = repo_root / "src"
        if str(src_path) not in sys.path:
            sys.path.insert(0, str(src_path))
        from fourpixel_tpe.io_utils import cipher_preview_u8  # type: ignore
        from fourpixel_tpe.tpe import TPEConfig, encrypt_image  # type: ignore
        return TPEConfig, encrypt_image, cipher_preview_u8


def maybe_autogen_comp(orig: np.ndarray, item: CompItem, args) -> np.ndarray:
    """Auto-generate missing comparison images for labels {shared, per_channel}."""
    if item.path.exists():
        return load_u8_rgb(item.path)

    if item.label not in ("shared", "per_channel"):
        raise SystemExit(
            f"comparison file not found: {item.path}\n"
            "Use an existing file, or set label to shared/per_channel for auto-generation."
        )

    TPEConfig, encrypt_image, cipher_preview_u8 = _import_tpe_modules()
    cfg = TPEConfig(
        spe_mode=args.auto_spe_mode,
        block_size=args.auto_block_size,
        key_schedule_kind="logistic",
        key_schedule_cfg={
            "kind": "logistic",
            "master_key_hex": args.auto_master_key_hex,
            "image_id": args.auto_image_id,
            "mode": "continuous",
        },
        perm_kind="logistic",
        perm_cfg={
            "kind": "logistic",
            "master_key_hex": args.auto_master_key_hex,
            "image_id": args.auto_image_id,
            "seed_mode": "continuous",
        },
        channel_mode=item.label,
    )
    cipher = encrypt_image(orig, cfg)
    comp = cipher_preview_u8(cipher, spe_mode=cfg.spe_mode)
    item.path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(comp, mode="RGB").save(item.path)
    print(f"[autogen] {item.label} -> {item.path}")
    return comp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", type=Path, required=True, help="Path to original (plaintext) image")
    ap.add_argument(
        "--comp",
        type=parse_comp,
        action="append",
        required=True,
        help="Comparison image as path=label (repeatable)",
    )
    ap.add_argument(
        "--block-sizes",
        type=int,
        nargs="+",
        default=[8, 16, 32, 64],
        help="Block sizes for thumbnail curves",
    )
    ap.add_argument(
        "--resize-scale",
        type=float,
        default=0.25,
        help="Scale factor for anti-aliasing resize metrics (default: 0.25)",
    )
    ap.add_argument(
        "--resamplers",
        nargs="+",
        choices=sorted(RESAMPLER_MAP.keys()),
        default=["box", "bilinear", "bicubic", "lanczos"],
        help="Pillow resamplers for anti-aliasing comparison",
    )
    ap.add_argument(
        "--report-csv",
        type=Path,
        default=None,
        help="Optional CSV path for resize-metric table",
    )
    ap.add_argument(
        "--auto-master-key-hex",
        default="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        help="Master key used when auto-generating missing comps for shared/per_channel labels",
    )
    ap.add_argument(
        "--auto-image-id",
        default="thumb_auto",
        help="Image ID used when auto-generating missing comps",
    )
    ap.add_argument(
        "--auto-block-size",
        type=int,
        default=64,
        help="Block size used when auto-generating missing comps",
    )
    ap.add_argument(
        "--auto-spe-mode",
        choices=["3px", "4px"],
        default="4px",
        help="SPE mode used when auto-generating missing comps",
    )
    ap.add_argument("--out", type=Path, default=Path("thumb_ssim_from_existing.png"))

    args = ap.parse_args()

    orig = load_u8_rgb(args.orig)

    resolved: list[tuple[str, Path, np.ndarray]] = []
    for item in args.comp:
        comp = maybe_autogen_comp(orig, item, args)
        resolved.append((item.label, item.path, comp))

    # Full-res metrics
    print(f"[orig] {args.orig} shape={orig.shape}")
    for label, path, comp in resolved:
        if comp.shape != orig.shape:
            raise SystemExit(f"Shape mismatch: {path} {comp.shape} vs orig {orig.shape}")
        exact = bool(np.array_equal(orig, comp))
        p = psnr_u8(orig, comp)
        s = ssim_u8(orig, comp)
        print(f"[{label}] exact_match={exact}  PSNR={p}  SSIM={s}")

    # Resize-based thumbnail metrics (anti-aliasing filters)
    print("\n[resize metrics] plaintext thumbnail vs comparison thumbnail")
    print("label,resampler,scale,ssim,psnr")
    resize_rows: list[dict[str, object]] = []
    for label, _path, comp in resolved:
        for rs in args.resamplers:
            tp = resize_with_resampler(orig, args.resize_scale, rs)
            tc = resize_with_resampler(comp, args.resize_scale, rs)
            s_val = ssim_u8(tp, tc)
            p_val = psnr_u8(tp, tc)
            row = {
                "label": label,
                "resampler": rs,
                "scale": float(args.resize_scale),
                "ssim": float(s_val),
                "psnr": float(p_val),
            }
            resize_rows.append(row)
            print(f"{label},{rs},{args.resize_scale},{s_val:.6f},{p_val:.6f}")

    if args.report_csv is not None:
        args.report_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.report_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["label", "resampler", "scale", "ssim", "psnr"])
            w.writeheader()
            for row in resize_rows:
                w.writerow(row)
        print(f"[saved] {args.report_csv}")

    # Thumbnail curves
    blocks = args.block_sizes
    blocks_sorted = sorted(set(blocks))

    tp_cache = {b: thumbnail_from_blocks(orig, b) for b in blocks_sorted}

    curves = []
    for label, _path, comp in resolved:
        ys = []
        for b in blocks_sorted:
            tc = thumbnail_from_blocks(comp, b)
            ys.append(ssim_u8(tp_cache[b], tc))
        curves.append((label, ys))

    # Plot
    plt.figure()
    for label, ys in curves:
        plt.plot(blocks_sorted, ys, marker="o", label=label)
    plt.title("Thumbnail SSIM (original vs comparison thumbnails)")
    plt.xlabel("block_size")
    plt.ylabel("SSIM")
    plt.grid(True)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print(f"\n[saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
