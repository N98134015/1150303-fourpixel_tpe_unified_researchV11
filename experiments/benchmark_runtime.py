
"""
experiments/benchmark_runtime.py

Runtime benchmark comparing:
- AES-CTR (PyCryptodome)
- ChaCha20 (PyCryptodome)
- TPE-SPE (this repo): logistic baseline and/or MCML upgrade

This benchmark complements `experiments/run_comprehensive_experiment.py`:
- It focuses on *runtime baselines* often requested by reviewers.
- It exports a CSV suitable for paper tables.

Usage:
  python experiments/benchmark_runtime.py --input-dir images --out-csv out/runtime_baselines.csv ^
    --block-sizes 16 32 --spe-modes 3px 4px ^
    --key-kinds logistic mcml --perm-kinds logistic mcml ijcml ^
    --master-key-hex 001122... --repeats 10
"""
from __future__ import annotations

import sys
from pathlib import Path
_THIS = Path(__file__).resolve()
_REPO = _THIS.parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import argparse
import csv
import time
from typing import Callable, Tuple, List

import numpy as np

from Crypto.Cipher import AES, ChaCha20
from Crypto.Random import get_random_bytes

from fourpixel_tpe.io_utils import imread_u8
from fourpixel_tpe.tpe import TPEConfig, encrypt_image, decrypt_image


def _iter_images(input_path: Path, exts=(".png", ".jpg", ".jpeg", ".bmp")) -> List[Path]:
    input_path = Path(str(input_path).strip())
    if input_path.is_file():
        return [input_path]
    files: List[Path] = []
    for p in sorted(input_path.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return files


def bench_one(fn: Callable[[], None], repeats: int) -> Tuple[float, float]:
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1000.0)
    return float(np.mean(ts)), float(np.std(ts, ddof=1) if repeats > 1 else 0.0)


def _key_bytes(master_key_hex: str, n: int) -> bytes:
    s = master_key_hex.strip().lower()
    if s.startswith("0x"):
        s = s[2:]
    if len(s) % 2 == 1:
        s = "0" + s
    b = bytes.fromhex(s)
    if len(b) >= n:
        return b[:n]
    # pad deterministically
    return (b + b"\x00" * n)[:n]


def build_cfg(*, spe_mode: str, block_size: int, key_kind: str, perm_kind: str, perm_seed_mode: str, master_key_hex: str, image_id: str) -> TPEConfig:
    return TPEConfig(
        spe_mode=spe_mode,
        block_size=int(block_size),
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--repeats", type=int, default=10)

    ap.add_argument("--block-sizes", nargs="+", type=int, default=[16, 32, 64])
    ap.add_argument("--spe-modes", nargs="+", default=["3px", "4px"])
    ap.add_argument("--key-kinds", nargs="+", default=["logistic"])
    ap.add_argument("--perm-kinds", nargs="+", default=["logistic"])
    ap.add_argument("--perm-seed-mode", choices=["fixed", "continuous", "per_block"], default="continuous")
    ap.add_argument("--master-key-hex", required=True)

    args = ap.parse_args()

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    img_files = _iter_images(Path(args.input_dir))
    if not img_files:
        raise SystemExit("No images found")

    # prepare baseline keys/nonces (fixed for determinism)
    aes_key = _key_bytes(args.master_key_hex, 16)
    chacha_key = _key_bytes(args.master_key_hex, 32)
    aes_nonce = b"01234567"          # 8 bytes (PyCryptodome CTR nonce)
    chacha_nonce = b"0123456789ab"   # 12 bytes

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "image", "H", "W", "C",
            "scheme", "spe_mode", "block_size", "key_kind", "perm_kind", "perm_seed_mode",
            "enc_ms_mean", "enc_ms_std", "dec_ms_mean", "dec_ms_std",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for img_path in img_files:
            img = imread_u8(img_path)
            h, w0 = img.shape[:2]
            c = 3 if img.ndim == 3 else 1
            image_id = img_path.stem
            pt = img.tobytes()

            # AES-CTR baseline
            def _aes_enc():
                cipher = AES.new(aes_key, AES.MODE_CTR, nonce=aes_nonce)
                _ = cipher.encrypt(pt)

            def _aes_dec():
                cipher = AES.new(aes_key, AES.MODE_CTR, nonce=aes_nonce)
                ct = cipher.encrypt(pt)  # re-encrypt for fair in-memory
                cipher2 = AES.new(aes_key, AES.MODE_CTR, nonce=aes_nonce)
                _ = cipher2.decrypt(ct)

            aes_enc_mean, aes_enc_std = bench_one(_aes_enc, args.repeats)
            aes_dec_mean, aes_dec_std = bench_one(_aes_dec, args.repeats)
            w.writerow(
                {
                    "image": img_path.name,
                    "H": h, "W": w0, "C": c,
                    "scheme": "AES-CTR",
                    "spe_mode": "", "block_size": "", "key_kind": "", "perm_kind": "", "perm_seed_mode": "",
                    "enc_ms_mean": aes_enc_mean, "enc_ms_std": aes_enc_std,
                    "dec_ms_mean": aes_dec_mean, "dec_ms_std": aes_dec_std,
                }
            )

            # ChaCha20 baseline
            def _chacha_enc():
                cipher = ChaCha20.new(key=chacha_key, nonce=chacha_nonce)
                _ = cipher.encrypt(pt)

            def _chacha_dec():
                cipher = ChaCha20.new(key=chacha_key, nonce=chacha_nonce)
                ct = cipher.encrypt(pt)
                cipher2 = ChaCha20.new(key=chacha_key, nonce=chacha_nonce)
                _ = cipher2.decrypt(ct)

            cc_enc_mean, cc_enc_std = bench_one(_chacha_enc, args.repeats)
            cc_dec_mean, cc_dec_std = bench_one(_chacha_dec, args.repeats)
            w.writerow(
                {
                    "image": img_path.name,
                    "H": h, "W": w0, "C": c,
                    "scheme": "ChaCha20",
                    "spe_mode": "", "block_size": "", "key_kind": "", "perm_kind": "", "perm_seed_mode": "",
                    "enc_ms_mean": cc_enc_mean, "enc_ms_std": cc_enc_std,
                    "dec_ms_mean": cc_dec_mean, "dec_ms_std": cc_dec_std,
                }
            )

            # TPE-SPE variants
            for bs in args.block_sizes:
                for spe_mode in args.spe_modes:
                    for kk in args.key_kinds:
                        for pk in args.perm_kinds:
                            cfg = build_cfg(
                                spe_mode=spe_mode,
                                block_size=bs,
                                key_kind=kk,
                                perm_kind=pk,
                                perm_seed_mode=args.perm_seed_mode,
                                master_key_hex=args.master_key_hex,
                                image_id=image_id,
                            )

                            holder = {}

                            def _enc():
                                holder["c"] = encrypt_image(img, cfg)

                            def _dec():
                                if "c" not in holder:
                                    holder["c"] = encrypt_image(img, cfg)
                                ciph = holder["c"]
                                if cfg.spe_mode == "4px":
                                    ciph = ciph.astype(np.int16, copy=False)
                                else:
                                    ciph = ciph.astype(np.uint8, copy=False)
                                dec = decrypt_image(ciph, cfg)
                                assert dec.shape == img.shape

                            enc_mean, enc_std = bench_one(_enc, args.repeats)
                            dec_mean, dec_std = bench_one(_dec, args.repeats)

                            w.writerow(
                                {
                                    "image": img_path.name,
                                    "H": h, "W": w0, "C": c,
                                    "scheme": "TPE-SPE",
                                    "spe_mode": spe_mode,
                                    "block_size": bs,
                                    "key_kind": kk,
                                    "perm_kind": pk,
                                    "perm_seed_mode": args.perm_seed_mode,
                                    "enc_ms_mean": enc_mean,
                                    "enc_ms_std": enc_std,
                                    "dec_ms_mean": dec_mean,
                                    "dec_ms_std": dec_std,
                                }
                            )

    print(f"Saved runtime CSV: {out_csv}")


if __name__ == "__main__":
    main()
