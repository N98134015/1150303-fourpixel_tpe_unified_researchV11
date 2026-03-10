
"""
experiments/run_comprehensive_experiment.py

Major-Revision oriented experiment driver for:
- Runtime
- Security statistics
- CPA (local-difference chosen-plaintext)
- Key sensitivity (1-bit key flip)
- Robustness (noise / crop / JPEG) + robustness curves

This script is designed for "Option A" rigor:
- exports both long-form raw records and aggregated mean/std summaries
- uses a consistent experimental pipeline across methods
- supports logistic baseline + MCML upgrade narrative (swap key_kind/perm_kind)

Outputs under --out-dir:
  runtime.csv, runtime_mean.csv
  security.csv, security_mean.csv
  thumbnail.csv, thumbnail_mean.csv
  cpa.csv, cpa_mean.csv
  keysens.csv, keysens_mean.csv
  robustness.csv, robustness_mean.csv
  run_meta.json

Typical usage:
  python experiments/run_comprehensive_experiment.py ^
    --input-dir images --out-dir out/grid ^
    --spe-modes 3px 4px --block-sizes 8 16 32 ^
    --key-kinds logistic mcml --perm-kinds logistic mcml ijcml ^
    --perm-seed-modes continuous ^
    --key-modes continuous ^
    --master-key-hex 001122... ^
    --runtime-repeats 5 ^
    --noise-sigmas 2 4 8 16 32 --sp-probs 0.01 0.03 0.05 ^
    --crop-fracs 0.05 0.1 0.2 --jpeg-qualities 90 70 50 ^
    --robust-cipher-as-u8

Notes:
- JPEG robustness is only meaningful for uint8 transport. For 4px int16 cipher,
  --robust-cipher-as-u8 quantizes cipher into 8-bit (lossy) *before* JPEG roundtrip,
  to simulate "ciphertext stored as normal image" scenarios.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import sys
import time

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

# Add ./src to path so script can be run from repo root without PYTHONPATH
_THIS = Path(__file__).resolve()
_REPO = _THIS.parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from fourpixel_tpe.io_utils import apply_center_crop_u8, jpeg_roundtrip_u8, imread_u8, cipher_preview_u8
from fourpixel_tpe.tpe import TPEConfig, encrypt_image, decrypt_image, thumbnail_from_blocks
from fourpixel_tpe.metrics import (
    basic_security_metrics,
    psnr_u8,
    ssim_u8,
    mse_u8,
    npcr_uaci_u8,
    histogram_chi_square_u8,
    diffusion_metrics_global_local_diff,
    disrupt_metrics_u8,
    block_sum_mse,
)

# Reuse robustness disturbance primitives from the standalone script


# -----------------------------
# Progress heartbeat + CSV flush
# -----------------------------

class ProgressReporter:
    """Periodic heartbeat printer for long runs.

    Why this is necessary:
    - Argparse flags alone do nothing. We must *call* a heartbeat function repeatedly inside the grid loop.
    - The print() calls use flush=True; if you redirect output to a file, prefer `python -u` or PYTHONUNBUFFERED=1.
    """

    def __init__(self, interval_sec: int = 60):
        self.interval_sec = max(int(interval_sec), 0)
        self.t0 = time.monotonic()
        self.t_last = self.t0

    def heartbeat(self, msg: str, *, force: bool = False) -> None:
        if self.interval_sec <= 0 and not force:
            return
        now = time.monotonic()
        if force or (now - self.t_last) >= self.interval_sec:
            elapsed = now - self.t0
            print(f"[heartbeat +{elapsed:8.1f}s] {msg}", flush=True)
            self.t_last = now


class CsvSink:
    """Buffered CSV appender with periodic flushing.

    Motivation:
    - The original script only wrote CSV at the very end.
    - For a long grid (many configs × images), an interruption would lose everything.
    - This sink writes incrementally and flushes every N seconds.
    """

    def __init__(self, out_dir: Path, *, flush_interval_sec: int = 600, overwrite: bool = True):
        self.out_dir = Path(out_dir)
        self.flush_interval_sec = max(int(flush_interval_sec), 0)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.paths: Dict[str, Path] = {}
        self.buffers: Dict[str, List[Dict[str, Any]]] = {}
        self.fieldnames: Dict[str, List[str]] = {}
        self.n_written: Dict[str, int] = {}

        for name in ["runtime", "security", "thumbnail", "cpa", "keysens", "robustness"]:
            p = self.out_dir / f"{name}.csv"
            if overwrite and p.exists():
                p.unlink()
            self.paths[name] = p
            self.buffers[name] = []
            self.fieldnames[name] = []
            self.n_written[name] = 0

        self.t_last_flush = time.monotonic()

    def append(self, name: str, row: Dict[str, Any]) -> None:
        self.buffers[name].append(row)

    def _ensure_fieldnames(self, name: str, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        if not self.fieldnames[name]:
            self.fieldnames[name] = list(rows[0].keys())
        existing = set(self.fieldnames[name])
        for r in rows:
            for k in r.keys():
                if k not in existing:
                    self.fieldnames[name].append(k)
                    existing.add(k)

    def flush(self, *, force: bool = False) -> None:
        if self.flush_interval_sec <= 0 and not force:
            return
        now = time.monotonic()
        if (not force) and (now - self.t_last_flush) < self.flush_interval_sec:
            return

        for name, rows in list(self.buffers.items()):
            if not rows:
                continue
            path = self.paths[name]
            self._ensure_fieldnames(name, rows)
            fns = self.fieldnames[name]
            write_header = not path.exists()
            with path.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fns)
                if write_header:
                    w.writeheader()
                for r in rows:
                    w.writerow({k: r.get(k, None) for k in fns})
                f.flush()
            self.n_written[name] += len(rows)
            self.buffers[name] = []
        self.t_last_flush = now

    def stats_str(self) -> str:
        return " ".join([f"{k}:{self.n_written.get(k,0)}" for k in ["runtime","security","thumbnail","cpa","keysens","robustness"]])


# -----------------------------
# Robustness disturbance ops (u8)
# -----------------------------

def apply_gaussian_noise_u8(img_u8: np.ndarray, sigma: float, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    if img_u8.dtype != np.uint8:
        img_u8 = np.clip(img_u8, 0, 255).astype(np.uint8)
    if rng is None:
        noise = np.random.normal(0.0, float(sigma), size=img_u8.shape)
    else:
        noise = rng.normal(0.0, float(sigma), size=img_u8.shape)
    out = img_u8.astype(np.float32) + noise.astype(np.float32)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def apply_saltpepper_u8(img_u8: np.ndarray, prob: float, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    if img_u8.dtype != np.uint8:
        img_u8 = np.clip(img_u8, 0, 255).astype(np.uint8)
    p = float(prob)
    if p <= 0:
        return img_u8.copy()
    if rng is None:
        r = np.random.random(size=img_u8.shape[:2])
    else:
        r = rng.random(size=img_u8.shape[:2])
    out = img_u8.copy()
    # salt (255) and pepper (0)
    salt = r < (p / 2.0)
    pepper = (r >= (p / 2.0)) & (r < p)
    if out.ndim == 2:
        out[salt] = 255
        out[pepper] = 0
    else:
        out[salt, :] = 255
        out[pepper, :] = 0
    return out

def _iter_images(input_path: Path, exts=(".png", ".jpg", ".jpeg", ".bmp")) -> List[Path]:
    input_path = Path(str(input_path).strip())
    if input_path.is_file():
        return [input_path]
    files: List[Path] = []
    for p in sorted(input_path.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return files


def _flip_one_bit_in_hex(hex_str: str, bit_index: int = 0) -> str:
    # flip bit_index (0 = LSB of last byte)
    s = hex_str.strip().lower()
    if s.startswith("0x"):
        s = s[2:]
    if len(s) % 2 == 1:
        s = "0" + s
    b = bytearray.fromhex(s)
    if len(b) == 0:
        raise ValueError("empty key")
    byte_idx = len(b) - 1 - (bit_index // 8)
    bit = bit_index % 8
    b[byte_idx] ^= (1 << bit)
    return b.hex()


def build_cfg(
    *,
    spe_mode: str,
    block_size: int,
    key_kind: str,
    perm_kind: str,
    key_mode: str,
    perm_seed_mode: str,
    master_key_hex: str,
    image_id: str,
    channel_mode: str,
    burn_in: int,
    lattice_size: int,
) -> TPEConfig:
    key_cfg = {
        "kind": key_kind,
        "master_key_hex": master_key_hex,
        "image_id": image_id,
        "mode": key_mode,
        "burn_in": burn_in,
        "lattice_size": lattice_size,
    }
    perm_cfg = {
        "kind": perm_kind,
        "master_key_hex": master_key_hex,
        "image_id": image_id,
        "seed_mode": perm_seed_mode,
        "burn_in": burn_in,
        "lattice_size": lattice_size,
    }
    return TPEConfig(
        spe_mode=spe_mode,
        block_size=int(block_size),
        key_schedule_kind=key_kind,
        key_schedule_cfg=key_cfg,
        perm_kind=perm_kind,
        perm_cfg=perm_cfg,
        channel_mode=channel_mode,
    )


def _time_fn(fn, repeats: int = 3) -> float:
    # returns mean milliseconds
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    return float(np.mean(times))


def eval_thumbnail_metrics(img_u8: np.ndarray, cipher_u8: np.ndarray, block_size: int) -> Dict[str, float]:
    thumb_plain = thumbnail_from_blocks(img_u8, block_size)
    thumb_cipher = thumbnail_from_blocks(cipher_u8, block_size)
    # Convert to uint8 for metrics (they are averages; rounding matches typical thumbnail rendering)
    tp = np.clip(np.round(thumb_plain), 0, 255).astype(np.uint8)
    tc = np.clip(np.round(thumb_cipher), 0, 255).astype(np.uint8)
    return {
        "thumb_mse": float(mse_u8(tp, tc)),
        "thumb_psnr": float(psnr_u8(tp, tc)),
        "thumb_ssim": float(ssim_u8(tp, tc)),
    }


def eval_key_sensitivity(img_u8: np.ndarray, cfg: TPEConfig, *, bit_index: int = 0) -> Dict[str, float]:
    # Encrypt with original key
    cipher1 = encrypt_image(img_u8, cfg)
    c1u8 = cipher_preview_u8(cipher1, spe_mode=cfg.spe_mode)

    # Encrypt with one-bit-flipped key (all else same)
    flipped = _flip_one_bit_in_hex(cfg.key_schedule_cfg["master_key_hex"], bit_index=bit_index)
    cfg2 = build_cfg(
        spe_mode=cfg.spe_mode,
        block_size=cfg.block_size,
        key_kind=cfg.key_schedule_kind,
        perm_kind=cfg.perm_kind,
        key_mode=cfg.key_schedule_cfg.get("mode", "continuous"),
        perm_seed_mode=cfg.perm_cfg.get("seed_mode", "continuous"),
        master_key_hex=flipped,
        image_id=cfg.key_schedule_cfg.get("image_id", "img"),
        channel_mode=cfg.channel_mode,
        burn_in=int(cfg.key_schedule_cfg.get("burn_in", 64)),
        lattice_size=int(cfg.key_schedule_cfg.get("lattice_size", 16)),
    )
    cipher2 = encrypt_image(img_u8, cfg2)
    c2u8 = cipher_preview_u8(cipher2, spe_mode=cfg2.spe_mode)

    npcr, uaci = npcr_uaci_u8(c1u8, c2u8)
    return {"keysens_npcr": float(npcr), "keysens_uaci": float(uaci)}


def eval_cpa_localdiff(img_u8: np.ndarray, cfg: TPEConfig, *, delta: int = 1) -> Dict[str, float]:
    """
    Chosen-plaintext local-difference test (CPA-style probe):

      1) Change ONE plaintext pixel by +delta (mod 256)
      2) Encrypt both images
      3) Measure diffusion on ciphertext previews via:
         - global NPCR/UACI
         - local  NPCR/UACI (restricted to the block containing the perturbed pixel)
         - diff   = global - local

    This is **not** a full CPA attack implementation; it is an *avalanche/diffusion diagnostic*
    frequently requested by reviewers.
    """
    cipher1 = encrypt_image(img_u8, cfg)
    c1u8 = cipher_preview_u8(cipher1, spe_mode=cfg.spe_mode)

    mod = img_u8.copy()
    H, W = mod.shape[:2]
    y, x = H // 2, W // 2  # deterministic center pixel
    if mod.ndim == 3:
        mod[y, x, 0] = np.uint8((int(mod[y, x, 0]) + delta) % 256)
    else:
        mod[y, x] = np.uint8((int(mod[y, x]) + delta) % 256)

    cipher2 = encrypt_image(mod, cfg)
    c2u8 = cipher_preview_u8(cipher2, spe_mode=cfg.spe_mode)

    # Global diffusion (backward compatible keys)
    npcr_g, uaci_g = npcr_uaci_u8(c1u8, c2u8)

    # Global/local/diff (extended keys)
    dmet = diffusion_metrics_global_local_diff(
        c1u8,
        c2u8,
        block_size=int(cfg.block_size),
        perturbed_y=int(y),
        perturbed_x=int(x),
    )

    # thumbnail leakage: compare plaintext thumbnail and cipher thumbnail
    thumb_plain = thumbnail_from_blocks(img_u8, cfg.block_size)
    thumb_cipher = thumbnail_from_blocks(c1u8, cfg.block_size)
    tp = np.clip(np.round(thumb_plain), 0, 255).astype(np.uint8)
    tc = np.clip(np.round(thumb_cipher), 0, 255).astype(np.uint8)
    thumb_ssim = float(ssim_u8(tp, tc))

    return {
        # legacy
        "cpa_npcr": float(npcr_g),
        "cpa_uaci": float(uaci_g),
        "thumb_ssim": float(thumb_ssim),
        # explicit / extended
        "cpa_npcr_global": float(dmet["npcr_global"]),
        "cpa_uaci_global": float(dmet["uaci_global"]),
        "cpa_npcr_local": float(dmet["npcr_local"]),
        "cpa_uaci_local": float(dmet["uaci_local"]),
        "cpa_npcr_diff": float(dmet["npcr_diff"]),
        "cpa_uaci_diff": float(dmet["uaci_diff"]),
        "perturb_y": int(y),
        "perturb_x": int(x),
        "local_y0": int(dmet["local_y0"]),
        "local_y1": int(dmet["local_y1"]),
        "local_x0": int(dmet["local_x0"]),
        "local_x1": int(dmet["local_x1"]),
    }


def eval_robustness(img_u8: np.ndarray, cfg: TPEConfig, *, cipher_as_u8: bool, noise_sigmas, sp_probs, crop_fracs, jpeg_qualities) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    cipher = encrypt_image(img_u8, cfg)

    # for robustness pipeline we must eventually decrypt, so we need an int16 cipher for 4px.
    # if cipher_as_u8, we quantize to u8, disturb, then cast back to int16 (lossy) for decrypt.
    if cfg.spe_mode == "4px":
        cipher_base = cipher.astype(np.int16, copy=False)
    else:
        cipher_base = cipher.astype(np.uint8, copy=False)

    def _decrypt_from(disturbed):
        if cfg.spe_mode == "4px":
            if disturbed.dtype != np.int16:
                disturbed = disturbed.astype(np.int16)
        else:
            if disturbed.dtype != np.uint8:
                disturbed = np.clip(disturbed, 0, 255).astype(np.uint8)
        return decrypt_image(disturbed, cfg)

    # Disturbance on ciphertext representation
    if cfg.spe_mode == "4px" and cipher_as_u8:
        # quantize to preview u8 (lossy transport simulation)
        base_u8 = cipher_preview_u8(cipher_base, spe_mode=cfg.spe_mode)
        # gaussian
        for sigma in noise_sigmas:
            du8 = apply_gaussian_noise_u8(base_u8, float(sigma))
            dec = _decrypt_from(du8.astype(np.int16))
            rows.append({"disturb": "gaussian", "param": float(sigma), "psnr": float(psnr_u8(img_u8, dec)), "ssim": float(ssim_u8(img_u8, dec))})
        # saltpepper
        for p in sp_probs:
            du8 = apply_saltpepper_u8(base_u8, float(p))
            dec = _decrypt_from(du8.astype(np.int16))
            rows.append({"disturb": "saltpepper", "param": float(p), "psnr": float(psnr_u8(img_u8, dec)), "ssim": float(ssim_u8(img_u8, dec))})
        # crop
        for frac in crop_fracs:
            du8 = apply_center_crop_u8(base_u8, float(frac))
            dec = _decrypt_from(du8.astype(np.int16))
            rows.append({"disturb": "crop", "param": float(frac), "psnr": float(psnr_u8(img_u8, dec)), "ssim": float(ssim_u8(img_u8, dec))})
        # jpeg
        for q in jpeg_qualities:
            du8 = jpeg_roundtrip_u8(base_u8, int(q))
            dec = _decrypt_from(du8.astype(np.int16))
            rows.append({"disturb": "jpeg", "param": float(q), "psnr": float(psnr_u8(img_u8, dec)), "ssim": float(ssim_u8(img_u8, dec))})
        return rows

    # Native dtype disturbances
    base = cipher_base
    if base.dtype != np.uint8:
        # for int16, we can still add noise (after clipping to safe range)
        # We'll operate in int16 domain by adding noise to a preview-cast then mapping back.
        base_u8 = cipher_preview_u8(base, spe_mode=cfg.spe_mode)
        for sigma in noise_sigmas:
            du8 = apply_gaussian_noise_u8(base_u8, float(sigma))
            dec = _decrypt_from(du8.astype(np.int16))
            rows.append({"disturb": "gaussian", "param": float(sigma), "psnr": float(psnr_u8(img_u8, dec)), "ssim": float(ssim_u8(img_u8, dec))})
        for p in sp_probs:
            du8 = apply_saltpepper_u8(base_u8, float(p))
            dec = _decrypt_from(du8.astype(np.int16))
            rows.append({"disturb": "saltpepper", "param": float(p), "psnr": float(psnr_u8(img_u8, dec)), "ssim": float(ssim_u8(img_u8, dec))})
        for frac in crop_fracs:
            du8 = apply_center_crop_u8(base_u8, float(frac))
            dec = _decrypt_from(du8.astype(np.int16))
            rows.append({"disturb": "crop", "param": float(frac), "psnr": float(psnr_u8(img_u8, dec)), "ssim": float(ssim_u8(img_u8, dec))})
        # JPEG is skipped unless cipher_as_u8
        return rows

    # uint8 cipher (3px): can do all, including jpeg
    for sigma in noise_sigmas:
        d = apply_gaussian_noise_u8(base, float(sigma))
        dec = _decrypt_from(d)
        rows.append({"disturb": "gaussian", "param": float(sigma), "psnr": float(psnr_u8(img_u8, dec)), "ssim": float(ssim_u8(img_u8, dec))})
    for p in sp_probs:
        d = apply_saltpepper_u8(base, float(p))
        dec = _decrypt_from(d)
        rows.append({"disturb": "saltpepper", "param": float(p), "psnr": float(psnr_u8(img_u8, dec)), "ssim": float(ssim_u8(img_u8, dec))})
    for frac in crop_fracs:
        d = apply_center_crop_u8(base, float(frac))
        dec = _decrypt_from(d)
        rows.append({"disturb": "crop", "param": float(frac), "psnr": float(psnr_u8(img_u8, dec)), "ssim": float(ssim_u8(img_u8, dec))})
    for q in jpeg_qualities:
        d = jpeg_roundtrip_u8(base, int(q))
        dec = _decrypt_from(d)
        rows.append({"disturb": "jpeg", "param": float(q), "psnr": float(psnr_u8(img_u8, dec)), "ssim": float(ssim_u8(img_u8, dec))})
    return rows


def aggregate_mean(df: pd.DataFrame, group_cols: List[str], value_cols: List[str]) -> pd.DataFrame:
    agg_dict = {c: ["mean", "std", "count"] for c in value_cols}
    g = df.groupby(group_cols, dropna=False).agg(agg_dict)
    # flatten columns
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.reset_index()
    # rename counts
    for c in value_cols:
        g = g.rename(columns={f"{c}_count": "n"})
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="directory or single image file")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--spe-modes", nargs="+", default=["3px", "4px"])
    ap.add_argument("--block-sizes", nargs="+", type=int, default=[8, 16, 32, 64])
    ap.add_argument("--key-kinds", nargs="+", default=["logistic", "mcml"])
    ap.add_argument("--perm-kinds", nargs="+", default=["logistic", "mcml", "ijcml"])
    ap.add_argument("--key-modes", nargs="+", default=["continuous"])
    ap.add_argument("--perm-seed-modes", nargs="+", default=["continuous"])
    ap.add_argument("--channel-modes", nargs="+", default=["shared"])
    ap.add_argument("--master-key-hex", required=True)
    ap.add_argument("--burn-in", type=int, default=64)
    ap.add_argument("--lattice-size", type=int, default=16)

    ap.add_argument("--runtime-repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--skip-runtime", action="store_true")
    ap.add_argument("--skip-security", action="store_true")
    ap.add_argument("--skip-thumbnail", action="store_true")
    ap.add_argument("--skip-cpa", action="store_true")
    ap.add_argument("--skip-keysens", action="store_true")
    ap.add_argument("--skip-robustness", action="store_true")

    ap.add_argument("--noise-sigmas", nargs="+", type=float, default=[2, 4, 8, 16, 32])
    ap.add_argument("--sp-probs", nargs="+", type=float, default=[0.01, 0.03, 0.05])
    ap.add_argument("--crop-fracs", nargs="+", type=float, default=[0.05, 0.1, 0.2])
    ap.add_argument("--jpeg-qualities", nargs="+", type=int, default=[90, 70, 50])
    ap.add_argument("--robust-cipher-as-u8", action="store_true")
    # Progress / flushing controls (important for long grids)
    ap.add_argument("--progress-interval-sec", type=int, default=60, help="print heartbeat every N seconds (0 disables)")
    ap.add_argument("--csv-flush-sec", type=int, default=600, help="flush CSV buffers every N seconds (0 disables)")

    args = ap.parse_args()

    # ------------------------------------------------------------
    # Robustness: JPEG on 4px cipher requires uint8 transport simulation
    # ------------------------------------------------------------
    # 4px mode produces an int16 cipher (sum can exceed 255). JPEG roundtrip
    # functions operate on uint8 images, so if the grid includes 4px and JPEG
    # qualities are requested, we must enable the "cipher as u8" path.
    #
    # This prevents robustness_mean.csv from having JPEG rows only for 3px.
    if (not args.skip_robustness) and ("4px" in (args.spe_modes or [])) and (args.jpeg_qualities) and (not args.robust_cipher_as_u8):
        print("[info] Detected 4px + JPEG robustness request. Auto-enabling --robust-cipher-as-u8 so 4px will also generate jpeg rows.", flush=True)
        args.robust_cipher_as_u8 = True

    random.seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_files = _iter_images(Path(args.input_dir))
    if not img_files:
        raise SystemExit(f"No images found under: {args.input_dir}")

    # records

    # grid
    grid = list(itertools.product(
        args.spe_modes,
        args.block_sizes,
        args.key_kinds,
        args.perm_kinds,
        args.key_modes,
        args.perm_seed_modes,
        args.channel_modes,
    ))

    progress = ProgressReporter(args.progress_interval_sec)
    sink = CsvSink(out_dir, flush_interval_sec=args.csv_flush_sec, overwrite=True)
    total_jobs = len(img_files) * len(grid)
    job_idx = 0
    progress.heartbeat(
        f"START images={len(img_files)} cfgs={len(grid)} total_jobs={total_jobs} out_dir={out_dir} progress_interval={args.progress_interval_sec}s csv_flush={args.csv_flush_sec}s",
        force=True,
    )

    for img_path in img_files:
        img = imread_u8(img_path)
        image_id = img_path.stem

        for (spe_mode, block_size, key_kind, perm_kind, key_mode, perm_seed_mode, channel_mode) in grid:
            cfg = build_cfg(
                spe_mode=spe_mode,
                block_size=block_size,
                key_kind=key_kind,
                perm_kind=perm_kind,
                key_mode=key_mode,
                perm_seed_mode=perm_seed_mode,
                master_key_hex=args.master_key_hex,
                image_id=image_id,
                channel_mode=channel_mode,
                burn_in=args.burn_in,
                lattice_size=args.lattice_size,
            )

            row_base = {
                "image_id": image_id,
                "spe_mode": spe_mode,
                "block_size": int(block_size),
                "key_kind": key_kind,
                "perm_kind": perm_kind,
                "key_mode": key_mode,
                "perm_seed_mode": perm_seed_mode,
                "channel_mode": channel_mode,
            }

            job_idx += 1
            progress.heartbeat(
                f"job {job_idx}/{total_jobs} | img {image_id} | {spe_mode} b{block_size} {key_kind}/{perm_kind} | written: {sink.stats_str()}"
            )

            # Runtime
            if not args.skip_runtime:
                # warm-up
                _ = encrypt_image(img, cfg)
                if spe_mode == "4px":
                    _ = decrypt_image(encrypt_image(img, cfg).astype(np.int16), cfg)
                else:
                    _ = decrypt_image(encrypt_image(img, cfg).astype(np.uint8), cfg)

                enc_ms = _time_fn(lambda: encrypt_image(img, cfg), repeats=args.runtime_repeats)

                def _dec():
                    c = encrypt_image(img, cfg)
                    if spe_mode == "4px":
                        c = c.astype(np.int16, copy=False)
                    else:
                        c = c.astype(np.uint8, copy=False)
                    _ = decrypt_image(c, cfg)

                dec_ms = _time_fn(_dec, repeats=args.runtime_repeats)

                sink.append("runtime", {**row_base, "encrypt_ms": float(enc_ms), "decrypt_ms": float(dec_ms)})

            # Encrypt once for analysis
            cipher = encrypt_image(img, cfg)
            cipher_u8 = cipher_preview_u8(cipher, spe_mode=cfg.spe_mode)

            # Security statistics
            if not args.skip_security:
                rep = basic_security_metrics(cipher_u8, corr_samples=5000, seed=args.seed).to_dict()
                chi2, pval = histogram_chi_square_u8(cipher_u8)
                rep["hist_chi_square"] = float(chi2)
                rep["hist_chi_pvalue"] = float(pval)
                # Disruption metrics (plain vs cipher preview)
                rep.update(disrupt_metrics_u8(img, cipher_u8))
                # Block-sum preservation sanity check (plain vs raw cipher)
                rep.update(block_sum_mse(img, cipher, block_size=cfg.block_size))
                sink.append("security", {**row_base, **rep})

            # Thumbnail metrics
            #
            # IMPORTANT:
            #   - thumb_* compares *plaintext thumbnail* vs *cipher thumbnail* and is a leakage proxy
            #     (higher SSIM => more thumbnail leakage). It is NOT a decryption-fidelity metric.
            #   - rt_* compares *plaintext* vs *decrypted plaintext* and is the correct lossless
            #     round-trip check (expect rt_exact_match=1, rt_psnr=inf, rt_ssim=1.0 for a perfect
            #     reversible cipher).
            if not args.skip_thumbnail:
                # (1) Cipher-preview thumbnail similarity (attacker sees u8 preview / u8 storage)
                tmet = eval_thumbnail_metrics(img, cipher_u8, cfg.block_size)

                # (2) Raw-cipher thumbnail similarity (sanity check in native cipher domain)
                tmet_raw = eval_thumbnail_metrics(img, cipher, cfg.block_size)
                tmet["thumb_psnr_raw"] = float(tmet_raw["thumb_psnr"])
                tmet["thumb_ssim_raw"] = float(tmet_raw["thumb_ssim"])

                # (3) Lossless round-trip quality (plaintext vs decrypted)
                dec = decrypt_image(cipher, cfg)
                tmet["rt_exact_match"] = int((img == dec).all())
                tmet["rt_mse"] = float(mse_u8(img, dec))
                tmet["rt_psnr"] = float(psnr_u8(img, dec))
                tmet["rt_ssim"] = float(ssim_u8(img, dec))

                sink.append("thumbnail", {**row_base, **tmet})

            # CPA local difference
            if not args.skip_cpa:
                cpa = eval_cpa_localdiff(img, cfg, delta=1)
                sink.append("cpa", {**row_base, **cpa})

            # Key sensitivity
            if not args.skip_keysens:
                ks = eval_key_sensitivity(img, cfg, bit_index=0)
                sink.append("keysens", {**row_base, **ks})

            # Robustness
            if not args.skip_robustness:
                rr = eval_robustness(
                    img,
                    cfg,
                    cipher_as_u8=bool(args.robust_cipher_as_u8),
                    noise_sigmas=args.noise_sigmas,
                    sp_probs=args.sp_probs,
                    crop_fracs=args.crop_fracs,
                    jpeg_qualities=args.jpeg_qualities,
                )
                for r in rr:
                    sink.append("robustness", {**row_base, **r})
            sink.flush()

    # Save CSVs (incremental writer already created raw CSV files)
    sink.flush(force=True)
    progress.heartbeat(f"RAW CSV done. written: {sink.stats_str()}  -> computing *_mean.csv ...", force=True)
    
    def load_df(name: str) -> Optional[pd.DataFrame]:
        p = out_dir / f"{name}.csv"
        if not p.exists():
            return None
        try:
            return pd.read_csv(p)
        except Exception:
            return None
    
    # same grouping keys as original implementation
    group_cols = ["spe_mode","block_size","key_kind","perm_kind","key_mode","perm_seed_mode","channel_mode"]
    
    df_runtime = load_df("runtime")
    if df_runtime is not None and len(df_runtime) > 0:
        rt_mean = df_runtime.groupby(group_cols, as_index=False)[["encrypt_ms","decrypt_ms"]].mean()
        rt_mean.to_csv(out_dir / "runtime_mean.csv", index=False)
    
    df_security = load_df("security")
    if df_security is not None and len(df_security) > 0:
        sec_cols = [c for c in df_security.columns if c not in (["image_id"] + group_cols)]
        sec_mean = df_security.groupby(group_cols, as_index=False)[sec_cols].mean()
        sec_mean.to_csv(out_dir / "security_mean.csv", index=False)
    
    df_thumb = load_df("thumbnail")
    if df_thumb is not None and len(df_thumb) > 0:
        thumb_cols = [c for c in df_thumb.columns if c not in (["image_id"] + group_cols)]
        thumb_mean = df_thumb.groupby(group_cols, as_index=False)[thumb_cols].mean()
        thumb_mean.to_csv(out_dir / "thumbnail_mean.csv", index=False)
    
    df_cpa = load_df("cpa")
    if df_cpa is not None and len(df_cpa) > 0:
        cpa_cols = [c for c in df_cpa.columns if c not in (["image_id"] + group_cols)]
        cpa_mean = df_cpa.groupby(group_cols, as_index=False)[cpa_cols].mean()
        cpa_mean.to_csv(out_dir / "cpa_mean.csv", index=False)
    
    df_ks = load_df("keysens")
    if df_ks is not None and len(df_ks) > 0:
        ks_cols = [c for c in df_ks.columns if c not in (["image_id"] + group_cols)]
        ks_mean = df_ks.groupby(group_cols, as_index=False)[ks_cols].mean()
        ks_mean.to_csv(out_dir / "keysens_mean.csv", index=False)
    
    df_rob = load_df("robustness")
    if df_rob is not None and len(df_rob) > 0:
        rob_cols = [c for c in df_rob.columns if c not in (["image_id"] + group_cols + ["disturb","param"])]
        rob_mean = df_rob.groupby(group_cols + ["disturb","param"], as_index=False)[rob_cols].mean()
        rob_mean.to_csv(out_dir / "robustness_mean.csv", index=False)
    
    meta = {
        "args": vars(args),
        "n_images": len(img_files),
        "n_cfg": len(grid),
        "total_jobs": total_jobs,
        "written_rows": sink.n_written,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    
    progress.heartbeat(f"ALL DONE. Outputs in: {out_dir}", force=True)


if __name__ == '__main__':
    main()
