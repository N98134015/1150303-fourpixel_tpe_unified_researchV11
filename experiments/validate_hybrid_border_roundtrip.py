"""Validate odd-size roundtrip and border block sum-difference statistics.

This script is designed for Q6 (border handling): it validates that odd-size
images can be decrypted exactly, and it now exports *direct block evidence*:
- n (pixels per block)
- hybrid plan (n4, n3, n_fallback)
- fallback trigger flag
- per-block sum difference (cipher_sum - plain_sum)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from fourpixel_tpe.spe_core import _hybrid_plan_4px
from fourpixel_tpe.tpe import TPEConfig, decrypt_image, encrypt_image


def _odd_between(rng: np.random.Generator, lo: int, hi: int) -> int:
    v = int(rng.integers(lo, hi + 1))
    if v % 2 == 0:
        v += 1
    return v


def _iter_block_records(
    plain: np.ndarray,
    cipher: np.ndarray,
    block_size: int,
    iter_index: int,
) -> list[dict[str, int]]:
    h, w = plain.shape[:2]
    b = int(block_size)
    nbh = (h + b - 1) // b
    nbw = (w + b - 1) // b
    out: list[dict[str, int]] = []
    block_index = 0
    for by in range(nbh):
        y0 = by * b
        y1 = min(y0 + b, h)
        for bx in range(nbw):
            x0 = bx * b
            x1 = min(x0 + b, w)

            bh = int(y1 - y0)
            bw = int(x1 - x0)
            n = int(bh * bw)
            n4, n3, nfb = _hybrid_plan_4px(n)

            ps = int(plain[y0:y1, x0:x1].astype(np.int64).sum())
            cs = int(cipher[y0:y1, x0:x1].astype(np.int64).sum())
            d = int(cs - ps)

            out.append(
                {
                    "iter_index": int(iter_index),
                    "image_h": int(h),
                    "image_w": int(w),
                    "block_index": int(block_index),
                    "by": int(by),
                    "bx": int(bx),
                    "is_border_block": int(by == (nbh - 1) or bx == (nbw - 1)),
                    "block_h": int(bh),
                    "block_w": int(bw),
                    "n_pixels": int(n),
                    "n_mod_4": int(n % 4),
                    "n4": int(n4),
                    "n3": int(n3),
                    "n_fallback": int(nfb),
                    "fallback_triggered": int(nfb > 0),
                    "plain_sum": int(ps),
                    "cipher_sum": int(cs),
                    "sum_diff": int(d),
                    "abs_sum_diff": int(abs(d)),
                    "nonzero_diff": int(d != 0),
                }
            )
            block_index += 1
    return out


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("out/validate_hybrid_border"))
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--min-size", type=int, default=65)
    ap.add_argument("--max-size", type=int, default=257)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--master-key-hex", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--details-mode",
        choices=("all", "nonzero", "none"),
        default="all",
        help="Per-block CSV output mode.",
    )
    ap.add_argument("--block-details-csv", type=Path, default=None)
    ap.add_argument("--n-summary-csv", type=Path, default=None)
    ap.add_argument("--fallback-summary-csv", type=Path, default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    cfg = TPEConfig(
        spe_mode="4px",
        block_size=args.block_size,
        key_schedule_kind="logistic",
        key_schedule_cfg={
            "kind": "logistic",
            "master_key_hex": args.master_key_hex,
            "image_id": "odd_size_validate",
            "mode": "continuous",
        },
        perm_kind="logistic",
        perm_cfg={
            "kind": "logistic",
            "master_key_hex": args.master_key_hex,
            "image_id": "odd_size_validate",
            "seed_mode": "continuous",
        },
        channel_mode="per_channel",
    )

    exact_count = 0
    nonzero_blocksum_images = 0
    total_nonzero_blocks = 0
    total_blocks = 0
    global_max_abs = 0.0
    total_fallback_blocks = 0
    total_nonfallback_blocks = 0
    nonzero_fallback_blocks = 0
    nonzero_nonfallback_blocks = 0

    total_by_n: dict[int, int] = defaultdict(int)
    nonzero_by_n: dict[int, int] = defaultdict(int)
    fallback_by_n: dict[int, int] = defaultdict(int)
    nonzero_examples: list[dict[str, int]] = []

    block_details_csv = args.block_details_csv or (args.out_dir / "hybrid_border_block_details.csv")
    n_summary_csv = args.n_summary_csv or (args.out_dir / "hybrid_border_n_summary.csv")
    fallback_summary_csv = args.fallback_summary_csv or (args.out_dir / "hybrid_border_fallback_summary.csv")

    block_writer = None
    block_file = None
    block_fields = [
        "iter_index",
        "image_h",
        "image_w",
        "block_index",
        "by",
        "bx",
        "is_border_block",
        "block_h",
        "block_w",
        "n_pixels",
        "n_mod_4",
        "n4",
        "n3",
        "n_fallback",
        "fallback_triggered",
        "plain_sum",
        "cipher_sum",
        "sum_diff",
        "abs_sum_diff",
        "nonzero_diff",
    ]
    if args.details_mode != "none":
        block_file = block_details_csv.open("w", encoding="utf-8", newline="")
        block_writer = csv.DictWriter(block_file, fieldnames=block_fields)
        block_writer.writeheader()

    for i in range(int(args.iters)):
        h = _odd_between(rng, args.min_size, args.max_size)
        w = _odd_between(rng, args.min_size, args.max_size)
        img = rng.integers(0, 256, size=(h, w), dtype=np.uint8)

        cipher = encrypt_image(img, cfg)
        dec = decrypt_image(cipher, cfg)
        if np.array_equal(img, dec):
            exact_count += 1

        image_nonzero_blocks = 0
        recs = _iter_block_records(img, cipher, args.block_size, i)
        for rec in recs:
            total_blocks += 1
            n = int(rec["n_pixels"])
            is_fb = bool(rec["fallback_triggered"])
            nz = bool(rec["nonzero_diff"])
            abs_d = float(rec["abs_sum_diff"])

            total_by_n[n] += 1
            if is_fb:
                total_fallback_blocks += 1
                fallback_by_n[n] += 1
            else:
                total_nonfallback_blocks += 1

            if nz:
                image_nonzero_blocks += 1
                total_nonzero_blocks += 1
                nonzero_by_n[n] += 1
                global_max_abs = max(global_max_abs, abs_d)
                if is_fb:
                    nonzero_fallback_blocks += 1
                else:
                    nonzero_nonfallback_blocks += 1
                if len(nonzero_examples) < 32:
                    nonzero_examples.append(rec)

            if block_writer is not None:
                if args.details_mode == "all":
                    block_writer.writerow(rec)
                elif args.details_mode == "nonzero" and nz:
                    block_writer.writerow(rec)

        if image_nonzero_blocks > 0:
            nonzero_blocksum_images += 1

        if (i + 1) % 1000 == 0:
            print(f"[progress] {i+1}/{args.iters}")

    if block_file is not None:
        block_file.close()

    n_rows: list[dict[str, object]] = []
    for n in sorted(total_by_n.keys()):
        t = int(total_by_n[n])
        nz = int(nonzero_by_n.get(n, 0))
        fb = int(fallback_by_n.get(n, 0))
        n_rows.append(
            {
                "n_pixels": int(n),
                "total_blocks": int(t),
                "nonzero_blocks": int(nz),
                "nonzero_ratio": float(nz / max(t, 1)),
                "fallback_blocks": int(fb),
                "fallback_ratio": float(fb / max(t, 1)),
            }
        )
    _write_csv(
        n_summary_csv,
        ["n_pixels", "total_blocks", "nonzero_blocks", "nonzero_ratio", "fallback_blocks", "fallback_ratio"],
        n_rows,
    )

    fb_rows = [
        {
            "bucket": "fallback",
            "total_blocks": int(total_fallback_blocks),
            "nonzero_blocks": int(nonzero_fallback_blocks),
            "nonzero_ratio": float(nonzero_fallback_blocks / max(total_fallback_blocks, 1)),
        },
        {
            "bucket": "nonfallback",
            "total_blocks": int(total_nonfallback_blocks),
            "nonzero_blocks": int(nonzero_nonfallback_blocks),
            "nonzero_ratio": float(nonzero_nonfallback_blocks / max(total_nonfallback_blocks, 1)),
        },
    ]
    _write_csv(
        fallback_summary_csv,
        ["bucket", "total_blocks", "nonzero_blocks", "nonzero_ratio"],
        fb_rows,
    )

    rep = {
        "iters": int(args.iters),
        "roundtrip_exact_count": int(exact_count),
        "roundtrip_exact_rate": float(exact_count / max(int(args.iters), 1)),
        "images_with_nonzero_blocksum_diff": int(nonzero_blocksum_images),
        "images_with_nonzero_blocksum_diff_rate": float(nonzero_blocksum_images / max(int(args.iters), 1)),
        "total_nonzero_blocks": int(total_nonzero_blocks),
        "total_blocks": int(total_blocks),
        "nonzero_block_ratio": float(total_nonzero_blocks / max(total_blocks, 1)),
        "global_max_abs_blocksum_diff": float(global_max_abs),
        "total_fallback_blocks": int(total_fallback_blocks),
        "total_nonfallback_blocks": int(total_nonfallback_blocks),
        "nonzero_fallback_blocks": int(nonzero_fallback_blocks),
        "nonzero_nonfallback_blocks": int(nonzero_nonfallback_blocks),
        "all_nonzero_blocks_are_fallback": bool(nonzero_nonfallback_blocks == 0),
        "n_values_with_nonzero": [int(x) for x in sorted(k for k, v in nonzero_by_n.items() if v > 0)],
        "details_mode": args.details_mode,
        "block_details_csv": str(block_details_csv) if args.details_mode != "none" else None,
        "n_summary_csv": str(n_summary_csv),
        "fallback_summary_csv": str(fallback_summary_csv),
        "nonzero_examples": nonzero_examples,
    }

    with (args.out_dir / "hybrid_border_roundtrip_report.json").open("w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)

    print(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"[saved] {args.out_dir / 'hybrid_border_roundtrip_report.json'}")
    if args.details_mode != "none":
        print(f"[saved] {block_details_csv}")
    print(f"[saved] {n_summary_csv}")
    print(f"[saved] {fallback_summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
