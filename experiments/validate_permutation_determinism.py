"""Validate permutation determinism and inverse correctness.

Checks (for each permutation kind):
1) Repeat N runs with the same key/image_id/block_index/block_key.
2) Confirm `perm` is bit-identical across runs.
3) Confirm inverse mapping correctness (`inv[perm] == arange` and `perm[inv] == arange`).
4) Emit a SHA256 fingerprint to support cross-platform comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from fourpixel_tpe.keystream import make_permutation


def build_perm_cfg(kind: str, master_key_hex: str, image_id: str, seed_mode: str) -> dict[str, object]:
    return {
        "kind": kind,
        "master_key_hex": master_key_hex,
        "image_id": image_id,
        "seed_mode": seed_mode,
        "burn_in": 64,
        "lattice_size": 16,
        "coupling": 0.08,
        "cross_coupling": 0.11,
    }


def sha256_bytes(x: bytes) -> str:
    return hashlib.sha256(x).hexdigest()


def validate_kind(
    *,
    kind: str,
    master_key_hex: str,
    image_id: str,
    seed_mode: str,
    repeats: int,
    n_pix: int,
    block_index: int,
    block_key: int,
) -> dict[str, object]:
    ref_perm = None
    ref_inv = None
    ref_perm_digest = ""
    ref_inv_digest = ""
    all_identical = True
    inv_ok_all = True
    seen_perm_digests = set()
    seen_inv_digests = set()

    for _ in range(repeats):
        cfg = build_perm_cfg(kind, master_key_hex, image_id, seed_mode)
        perm_sched = make_permutation(cfg)
        perm, inv = perm_sched.indices(n_pix=n_pix, block_index=block_index, key=block_key)

        perm = np.asarray(perm, dtype=np.int64)
        inv = np.asarray(inv, dtype=np.int64)
        inv_ok = np.array_equal(inv[perm], np.arange(n_pix, dtype=np.int64)) and np.array_equal(
            perm[inv], np.arange(n_pix, dtype=np.int64)
        )
        inv_ok_all = inv_ok_all and bool(inv_ok)

        pd = sha256_bytes(perm.tobytes(order="C"))
        idg = sha256_bytes(inv.tobytes(order="C"))
        seen_perm_digests.add(pd)
        seen_inv_digests.add(idg)

        if ref_perm is None:
            ref_perm = perm
            ref_inv = inv
            ref_perm_digest = pd
            ref_inv_digest = idg
        else:
            if not np.array_equal(perm, ref_perm) or not np.array_equal(inv, ref_inv):
                all_identical = False

    return {
        "kind": kind,
        "repeats": int(repeats),
        "n_pix": int(n_pix),
        "seed_mode": seed_mode,
        "all_runs_identical": bool(all_identical),
        "inverse_correct_all_runs": bool(inv_ok_all),
        "unique_perm_digests": int(len(seen_perm_digests)),
        "unique_inv_digests": int(len(seen_inv_digests)),
        "perm_sha256": ref_perm_digest,
        "inv_perm_sha256": ref_inv_digest,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("out/validate_permutation_determinism"))
    ap.add_argument("--kinds", nargs="+", default=["logistic", "cml", "mcml", "ijcml", "chacha20"])
    ap.add_argument("--master-key-hex", required=True)
    ap.add_argument("--image-id", default="perm_determinism_nonce")
    ap.add_argument("--seed-mode", default="per_block", choices=["fixed", "continuous", "per_block"])
    ap.add_argument("--repeats", type=int, default=1000)
    ap.add_argument("--n-pix", type=int, default=4096)
    ap.add_argument("--block-index", type=int, default=0)
    ap.add_argument("--block-key", type=int, default=137)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for kind in args.kinds:
        rep = validate_kind(
            kind=kind,
            master_key_hex=args.master_key_hex,
            image_id=args.image_id,
            seed_mode=args.seed_mode,
            repeats=int(args.repeats),
            n_pix=int(args.n_pix),
            block_index=int(args.block_index),
            block_key=int(args.block_key),
        )
        results.append(rep)
        print(
            f"[done] {kind}: identical={rep['all_runs_identical']}, "
            f"inv_ok={rep['inverse_correct_all_runs']}, "
            f"perm_digest={rep['perm_sha256'][:16]}..."
        )

    out = {
        "platform": {
            "python": platform.python_version(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "config": {
            "image_id": args.image_id,
            "seed_mode": args.seed_mode,
            "repeats": int(args.repeats),
            "n_pix": int(args.n_pix),
            "block_index": int(args.block_index),
            "block_key": int(args.block_key),
        },
        "results": results,
    }

    with (args.out_dir / "permutation_determinism_report.json").open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[saved] {args.out_dir / 'permutation_determinism_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
