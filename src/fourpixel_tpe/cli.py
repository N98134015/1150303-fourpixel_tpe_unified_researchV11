
"""
fourpixel_tpe.cli

Command-line utilities for:
- encrypt / decrypt
- eval (basic metrics + thumbnail metrics)

This CLI is intentionally lightweight; the full paper-oriented pipeline lives in
`experiments/run_comprehensive_experiment.py`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .io_utils import imread_u8, imwrite_u8, save_cipher_npz, load_cipher_npz, cipher_preview_u8
from .tpe import TPEConfig, encrypt_image, decrypt_image, thumbnail_from_blocks
from .metrics import (
    basic_security_metrics,
    psnr_u8,
    ssim_u8,
    histogram_chi_square_u8,
    histogram_chi_square_bytes,
    chi_square_gof_extras,
    plain_cipher_hist_distance_u8,
)


def _build_cfg(args, image_id: str) -> TPEConfig:
    key_cfg = {
        "kind": args.key_kind,
        "master_key_hex": args.master_key_hex,
        "image_id": image_id,
        "mode": args.key_mode,
        "burn_in": args.burn_in,
        "lattice_size": args.lattice_size,
    }
    perm_cfg = {
        "kind": args.perm_kind,
        "master_key_hex": args.master_key_hex,
        "image_id": image_id,
        "seed_mode": args.perm_seed_mode,
        "burn_in": args.burn_in,
        "lattice_size": args.lattice_size,
    }
    return TPEConfig(
        spe_mode=args.spe_mode,
        block_size=args.block_size,
        key_schedule_kind=args.key_kind,
        key_schedule_cfg=key_cfg,
        perm_kind=args.perm_kind,
        perm_cfg=perm_cfg,
        channel_mode=args.channel_mode,
    )


def cmd_encrypt(args) -> None:
    img = imread_u8(args.input)
    image_id = args.image_id or Path(args.input).stem
    cfg = _build_cfg(args, image_id=image_id)

    cipher = encrypt_image(img, cfg)

    # Save cipher as .npz (lossless for int16)
    meta = {
        "key_kind": args.key_kind,
        "perm_kind": args.perm_kind,
        "key_mode": args.key_mode,
        "perm_seed_mode": args.perm_seed_mode,
        "channel_mode": args.channel_mode,
        "image_id": image_id,
        # NOTE: we do NOT store the master key in meta by default.
    }
    save_cipher_npz(args.output, cipher, spe_mode=cfg.spe_mode, block_size=cfg.block_size, meta=meta)

    if args.preview:
        prev = cipher_preview_u8(cipher, spe_mode=cfg.spe_mode)
        imwrite_u8(args.preview, prev)


def cmd_decrypt(args) -> None:
    cipher, spe_mode, block_size, meta = load_cipher_npz(args.input)

    image_id = meta.get("image_id", Path(args.input).stem)
    # reconstruct cfg; require master key from user
    key_kind = args.key_kind or meta.get("key_kind", "logistic")
    perm_kind = args.perm_kind or meta.get("perm_kind", "logistic")
    key_mode = args.key_mode or meta.get("key_mode", "continuous")
    perm_seed_mode = args.perm_seed_mode or meta.get("perm_seed_mode", "continuous")
    channel_mode = args.channel_mode or meta.get("channel_mode", "per_channel")

    cfg = TPEConfig(
        spe_mode=spe_mode,
        block_size=block_size,
        key_schedule_kind=key_kind,
        key_schedule_cfg={
            "kind": key_kind,
            "master_key_hex": args.master_key_hex,
            "image_id": image_id,
            "mode": key_mode,
            "burn_in": args.burn_in,
            "lattice_size": args.lattice_size,
        },
        perm_kind=perm_kind,
        perm_cfg={
            "kind": perm_kind,
            "master_key_hex": args.master_key_hex,
            "image_id": image_id,
            "seed_mode": perm_seed_mode,
            "burn_in": args.burn_in,
            "lattice_size": args.lattice_size,
        },
        channel_mode=channel_mode,
    )

    dec = decrypt_image(cipher, cfg)
    imwrite_u8(args.output, dec)


def cmd_eval(args) -> None:
    img = imread_u8(args.input)
    image_id = args.image_id or Path(args.input).stem

    cfg = _build_cfg(args, image_id=image_id)
    cipher = encrypt_image(img, cfg)
    cipher_u8 = cipher_preview_u8(cipher, spe_mode=cfg.spe_mode)

    # Security metrics on cipher preview
    rep = basic_security_metrics(cipher_u8, corr_samples=args.corr_samples, seed=args.seed).to_dict()

    # Add histogram chi-square explicitly (MetricReport is immutable mapping)
    chi2, pval = histogram_chi_square_u8(cipher_u8)
    rep["hist_chi_square"] = float(chi2)
    rep["hist_chi_pvalue"] = float(pval)

    # Stable log p / reduced χ² for the legacy GOF
    H, W = cipher_u8.shape[:2]
    rep.update(chi_square_gof_extras(chi2, df=255, n=float(H * W), prefix="hist_chi"))

    # Byte-level GOF (raw cipher byte stream)
    b_chi2, b_pval, b_df, b_n = histogram_chi_square_bytes(cipher)
    rep["hist_byte_chi_square"] = float(b_chi2)
    rep["hist_byte_chi_pvalue"] = float(b_pval)
    rep.update(chi_square_gof_extras(b_chi2, df=b_df, n=b_n, prefix="hist_byte"))

    # Plain vs cipher histogram distances (not p-values)
    rep.update(plain_cipher_hist_distance_u8(img, cipher_u8, prefix="plain_cipher"))

    # Thumbnail metrics
    thumb_plain = thumbnail_from_blocks(img, cfg.block_size)
    thumb_cipher = thumbnail_from_blocks(cipher_u8, cfg.block_size)
    rep["thumb_psnr"] = float(psnr_u8(thumb_plain.astype(np.uint8), thumb_cipher.astype(np.uint8)))
    rep["thumb_ssim"] = float(ssim_u8(thumb_plain.astype(np.uint8), thumb_cipher.astype(np.uint8)))

    if args.do_diff:
        dec = decrypt_image(cipher.astype(np.int16) if cfg.spe_mode == "4px" else cipher.astype(np.uint8), cfg)
        rep["roundtrip_psnr"] = float(psnr_u8(img, dec))
        rep["roundtrip_ssim"] = float(ssim_u8(img, dec))

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
    else:
        print(json.dumps(rep, indent=2, ensure_ascii=False))

def cmd_compare(args) -> None:
    """
    Compare two images explicitly (Original vs Decrypted) and calculate PSNR/SSIM.
    This is useful for verifying file-based roundtrips.
    """
    path_a = Path(args.orig)
    path_b = Path(args.comp)

    if not path_a.exists():
        print(f"Error: Original file not found: {path_a}")
        return
    if not path_b.exists():
        print(f"Error: Comparison file not found: {path_b}")
        return

    img_a = imread_u8(str(path_a))
    img_b = imread_u8(str(path_b))

    if img_a.shape != img_b.shape:
        print(f"Warning: Shapes differ! {img_a.shape} vs {img_b.shape}")
        # 嘗試裁切到相同大小以進行計算 (防呆)
        h = min(img_a.shape[0], img_b.shape[0])
        w = min(img_a.shape[1], img_b.shape[1])
        img_a = img_a[:h, :w]
        img_b = img_b[:h, :w]

    # 計算指標
    p_val = psnr_u8(img_a, img_b)
    s_val = ssim_u8(img_a, img_b)
    is_exact = np.array_equal(img_a, img_b)

    rep = {
        "original": str(path_a),
        "comparison": str(path_b),
        "exact_match": bool(is_exact),
        "psnr": float(p_val),
        "ssim": float(s_val),
    }

    print(json.dumps(rep, indent=2, ensure_ascii=False))

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fourpixel_tpe", description="TPE tools (logistic baseline + MCML upgrade)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--spe-mode", choices=["3px", "4px"], default="4px")
        sp.add_argument("--block-size", type=int, default=16)
        sp.add_argument("--key-kind", choices=["logistic", "cml", "mcml", "chacha20"], default="logistic")
        sp.add_argument("--perm-kind", choices=["logistic", "cml", "mcml", "ijcml", "chacha20"], default="logistic")
        sp.add_argument("--key-mode", choices=["fixed", "continuous", "per_block"], default="continuous")
        sp.add_argument("--perm-seed-mode", choices=["fixed", "continuous", "per_block"], default="continuous")
        sp.add_argument("--master-key-hex", required=True, help="hex string (e.g., 64 hex chars for 256-bit)")
        sp.add_argument("--image-id", default=None, help="default: stem of input filename")
        sp.add_argument("--channel-mode", choices=["shared", "per_channel"], default="per_channel")
        sp.add_argument("--burn-in", type=int, default=64)
        sp.add_argument("--lattice-size", type=int, default=16)

    sp = sub.add_parser("encrypt", help="Encrypt an image -> cipher .npz")
    add_common(sp)
    sp.add_argument("-i", "--input", required=True)
    sp.add_argument("-o", "--output", required=True, help="output .npz")
    sp.add_argument("--preview", default=None, help="optional uint8 preview image path (png)")
    sp.set_defaults(func=cmd_encrypt)

    sp = sub.add_parser("decrypt", help="Decrypt cipher .npz -> image")
    add_common(sp)
    sp.add_argument("-i", "--input", required=True, help="cipher .npz")
    sp.add_argument("-o", "--output", required=True, help="output image (png)")
    sp.set_defaults(func=cmd_decrypt)

    # --- 新增這段 ---
    sp = sub.add_parser("compare", help="Compare two images (PSNR/SSIM)")
    sp.add_argument("orig", help="Path to original image")
    sp.add_argument("comp", help="Path to decrypted/comparison image")
    sp.set_defaults(func=cmd_compare)
    # ----------------

    sp = sub.add_parser("eval", help="Compute basic metrics for one image")
    add_common(sp)
    sp.add_argument("-i", "--input", required=True, help="input image")
    sp.add_argument("--output-json", default=None)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--corr-samples", type=int, default=5000)
    sp.add_argument("--do-diff", action="store_true", help="also compute round-trip PSNR/SSIM by decrypting")
    sp.set_defaults(func=cmd_eval)

    return p


def main(argv: Optional[list[str]] = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
