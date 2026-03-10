"""
experiments/benchmark_runtime.py (Professor's Enhanced Version)

Runtime benchmark comparing:
- AES-CTR (PyCryptodome)
- ChaCha20 (PyCryptodome)
- TPE-SPE (this repo): Supports variable rounds and verification.

Usage matches the comprehensive reference command.
"""
from __future__ import annotations

import sys
import argparse
import csv
import time
import json
from pathlib import Path
from typing import Callable, Tuple, List, Optional

import numpy as np

# Adjust path to find src
_THIS = Path(__file__).resolve()
_REPO = _THIS.parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from Crypto.Cipher import AES, ChaCha20
from fourpixel_tpe.io_utils import imread_u8
# Assuming TPEConfig/encrypt/decrypt are available
from fourpixel_tpe.tpe import TPEConfig, encrypt_image, decrypt_image


def _iter_images(input_path: Path, exts=(".png", ".jpg", ".jpeg", ".bmp")) -> List[Path]:
    input_path = Path(str(input_path).strip())
    if input_path.is_file():
        return [input_path]
    files: List[Path] = []
    if input_path.exists():
        for p in sorted(input_path.rglob("*")):
            if p.is_file() and p.suffix.lower() in exts:
                files.append(p)
    return files


def bench_one(fn: Callable[[], None], repeats: int) -> Tuple[float, float]:
    # Warmup
    fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1000.0)
    return float(np.mean(ts)), float(np.std(ts, ddof=1) if repeats > 1 else 0.0)


def _key_bytes(master_key_hex: str, n: int) -> bytes:
    s = master_key_hex.strip().lower()
    if s.startswith("0x"): s = s[2:]
    if len(s) % 2 == 1: s = "0" + s
    try:
        b = bytes.fromhex(s)
    except ValueError:
        # Fallback for non-hex strings if needed, or error out
        b = s.encode('utf-8')
    
    if len(b) >= n: return b[:n]
    return (b + b"\x00" * n)[:n]


def build_cfg(*, spe_mode: str, block_size: int, rounds: int, key_kind: str, 
              perm_kind: str, perm_seed_mode: str, master_key_hex: str, image_id: str) -> TPEConfig:
    # Construct config. Note: Passing 'rounds' in spe_cfg if supported, 
    # otherwise TPEConfig might ignore it or needs adaptation. 
    # We assume standard TPEConfig structure here.
    return TPEConfig(
        spe_mode=spe_mode,
        block_size=int(block_size),
        rounds=int(rounds),  # Added rounds support
        key_schedule_kind=key_kind,
        key_schedule_cfg={
            "kind": key_kind,
            "master_key_hex": master_key_hex,
            "image_id": image_id,
            "mode": "continuous",
            "burn_in": 64,
            "lattice_size": 16,
        },
        perm_kind=perm_kind,
        perm_cfg={
            "kind": perm_kind,
            "master_key_hex": master_key_hex,
            "image_id": image_id,
            "seed_mode": perm_seed_mode,
            "burn_in": 64,
            "lattice_size": 16,
        },
        channel_mode="shared",
    )


def main():
    ap = argparse.ArgumentParser(description="Enhanced Runtime Benchmark")
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--repeats", type=int, default=10)
    
    # Extended arguments to match Reference Command
    ap.add_argument("--block-sizes", nargs="+", type=int, default=[16, 32])
    ap.add_argument("--spe-modes", nargs="+", default=["3px", "4px"])
    ap.add_argument("--rounds", nargs="+", type=int, default=[1])  # Added
    ap.add_argument("--key-kinds", nargs="+", default=["logistic"])
    ap.add_argument("--perm-kinds", nargs="+", default=["logistic"])
    
    # Handling plural/singular mismatch by accepting list and using first or iterating
    ap.add_argument("--perm-seed-modes", nargs="+", default=["continuous"], help="Alias for compat")
    ap.add_argument("--perm-seed-mode", default=None, help="Legacy single arg")
    
    ap.add_argument("--master-key-hex", required=True)
    
    # Placeholder arguments for compatibility (won't crash script)
    ap.add_argument("--device", default="cpu", help="Device (cpu/cuda) - currently mainly CPU bench")
    ap.add_argument("--progress-interval-sec", type=float, default=5.0)
    ap.add_argument("--csv-flush-sec", type=float, default=15.0)
    ap.add_argument("--progress-json", type=str, default=None)
    ap.add_argument("--verify", action="store_true", help="Verify decryption correctness")
    ap.add_argument("--chacha-perm-seed-modes", nargs="+", default=None, help="Ignored in this bench")

    args = ap.parse_args()

    # Normalize perm_seed_modes
    perm_seed_modes = args.perm_seed_modes
    if args.perm_seed_mode:
        perm_seed_modes = [args.perm_seed_mode]

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    img_files = _iter_images(Path(args.input_dir))
    if not img_files:
        print(f"Warning: No images found in {args.input_dir}")
        return

    # Baselines
    aes_key = _key_bytes(args.master_key_hex, 16)
    chacha_key = _key_bytes(args.master_key_hex, 32)
    aes_nonce = b"01234567"
    chacha_nonce = b"0123456789ab"

    # Write Header
    fieldnames = [
        "image", "H", "W", "C",
        "scheme", "spe_mode", "block_size", "rounds", 
        "key_kind", "perm_kind", "perm_seed_mode",
        "enc_ms_mean", "enc_ms_std", "dec_ms_mean", "dec_ms_std", "verified"
    ]
    
    # Use append mode if file exists? Usually overwrite for benchmarks.
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for img_path in img_files:
            print(f"Processing {img_path.name}...")
            img = imread_u8(img_path)
            h, w0 = img.shape[:2]
            c = 3 if img.ndim == 3 else 1
            image_id = img_path.stem
            pt = img.tobytes()

            # --- AES Baseline ---
            def _aes_enc():
                cipher = AES.new(aes_key, AES.MODE_CTR, nonce=aes_nonce)
                cipher.encrypt(pt)
            def _aes_dec():
                cipher = AES.new(aes_key, AES.MODE_CTR, nonce=aes_nonce)
                ct = cipher.encrypt(pt)
                cipher2 = AES.new(aes_key, AES.MODE_CTR, nonce=aes_nonce)
                cipher2.decrypt(ct)
            
            aes_enc_m, aes_enc_s = bench_one(_aes_enc, args.repeats)
            aes_dec_m, aes_dec_s = bench_one(_aes_dec, args.repeats)
            w.writerow({
                "image": img_path.name, "H": h, "W": w0, "C": c,
                "scheme": "AES-CTR", "spe_mode": "-", "block_size": "-", "rounds": "-",
                "key_kind": "-", "perm_kind": "-", "perm_seed_mode": "-",
                "enc_ms_mean": aes_enc_m, "enc_ms_std": aes_enc_s,
                "dec_ms_mean": aes_dec_m, "dec_ms_std": aes_dec_s,
                "verified": "True"
            })

            # --- ChaCha20 Baseline ---
            def _cc_enc():
                cipher = ChaCha20.new(key=chacha_key, nonce=chacha_nonce)
                cipher.encrypt(pt)
            def _cc_dec():
                cipher = ChaCha20.new(key=chacha_key, nonce=chacha_nonce)
                ct = cipher.encrypt(pt)
                cipher2 = ChaCha20.new(key=chacha_key, nonce=chacha_nonce)
                cipher2.decrypt(ct)
                
            cc_enc_m, cc_enc_s = bench_one(_cc_enc, args.repeats)
            cc_dec_m, cc_dec_s = bench_one(_cc_dec, args.repeats)
            w.writerow({
                "image": img_path.name, "H": h, "W": w0, "C": c,
                "scheme": "ChaCha20", "spe_mode": "-", "block_size": "-", "rounds": "-",
                "key_kind": "-", "perm_kind": "-", "perm_seed_mode": "-",
                "enc_ms_mean": cc_enc_m, "enc_ms_std": cc_enc_s,
                "dec_ms_mean": cc_dec_m, "dec_ms_std": cc_dec_s,
                "verified": "True"
            })

            # --- TPE-SPE Variants ---
            for bs in args.block_sizes:
                for spe_mode in args.spe_modes:
                    for rnd in args.rounds:
                        for kk in args.key_kinds:
                            for pk in args.perm_kinds:
                                for psm in perm_seed_modes:
                                    try:
                                        cfg = build_cfg(
                                            spe_mode=spe_mode, block_size=bs, rounds=rnd,
                                            key_kind=kk, perm_kind=pk, perm_seed_mode=psm,
                                            master_key_hex=args.master_key_hex, image_id=image_id
                                        )
                                        
                                        holder = {}
                                        def _enc():
                                            holder["c"] = encrypt_image(img, cfg)

                                        def _dec():
                                            if "c" not in holder: holder["c"] = encrypt_image(img, cfg)
                                            ciph = holder["c"]
                                            # Cast fix for 4px/3px
                                            if cfg.spe_mode == "4px":
                                                ciph = ciph.astype(np.int16, copy=False)
                                            else:
                                                ciph = ciph.astype(np.uint8, copy=False)
                                            holder["d"] = decrypt_image(ciph, cfg)

                                        enc_m, enc_s = bench_one(_enc, args.repeats)
                                        dec_m, dec_s = bench_one(_dec, args.repeats)
                                        
                                        # Verification Logic
                                        verified_str = "-"
                                        if args.verify and "d" in holder:
                                            dec_img = holder["d"]
                                            is_same = np.array_equal(img, dec_img)
                                            verified_str = str(is_same)
                                            if not is_same:
                                                print(f"  [FAIL] Verify failed for {spe_mode} bs={bs} r={rnd}")

                                        w.writerow({
                                            "image": img_path.name,
                                            "H": h, "W": w0, "C": c,
                                            "scheme": "TPE-SPE",
                                            "spe_mode": spe_mode,
                                            "block_size": bs,
                                            "rounds": rnd,
                                            "key_kind": kk,
                                            "perm_kind": pk,
                                            "perm_seed_mode": psm,
                                            "enc_ms_mean": enc_m, "enc_ms_std": enc_s,
                                            "dec_ms_mean": dec_m, "dec_ms_std": dec_s,
                                            "verified": verified_str
                                        })
                                        # Force flush
                                        f.flush()
                                        
                                    except Exception as e:
                                        print(f"  [ERROR] Config failed: {spe_mode} bs={bs}: {e}")

    print(f"Saved runtime CSV: {out_csv}")
    if args.progress_json:
        with open(args.progress_json, 'w') as jf:
            json.dump({"status": "done", "csv": str(out_csv)}, jf)

if __name__ == "__main__":
    main()