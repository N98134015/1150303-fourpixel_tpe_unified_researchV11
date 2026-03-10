"""Reviewer-grade validation for extreme-group perturbation in 4px SPE.

Validation layers
-----------------
1) Theoretical state-space (no sampling):
   - Enumerate all reachable ciphertext states for value in {0, 255} and
     perturb in {False, True}, including both perturb pair modes.
2) Empirical all-key verification:
   - Sweep key in [keys_start, keys_end] (default 1..255).
   - For each key, sweep block_index in [0, samples_per_key-1].
   - Report coverage and roundtrip integrity.
3) Dataset impact:
   - Report extreme-group exposure rates on benchmark images.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image

from fourpixel_tpe.spe_core import (
    _case_layout_for_group,
    _derive_group_pair_keys,
    _hybrid_plan_4px,
    _modulus_from_partial_sum,
    _pair_indices_for_extreme,
    decrypt_block_4pixel,
    encrypt_block_4pixel,
    spe_decrypt_4px_block,
    spe_encrypt_4px_block,
)


PAIR_MODES: tuple[tuple[int, int], tuple[int, int]] = ((0, 1), (2, 3))


@dataclass(frozen=True)
class Scenario:
    name: str
    value: int
    perturb: bool


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(name="value_0_without_perturb", value=0, perturb=False),
    Scenario(name="value_0_with_perturb", value=0, perturb=True),
    Scenario(name="value_255_without_perturb", value=255, perturb=False),
    Scenario(name="value_255_with_perturb", value=255, perturb=True),
)


def _base_group(value: int) -> np.ndarray:
    return np.full((4,), int(value), dtype=np.int64)


def _apply_mode_pattern(value: int, pair_mode: tuple[int, int]) -> np.ndarray:
    g = _base_group(value)
    i, j = pair_mode
    if value == 0:
        g[i] += 1
        g[j] -= 1
    elif value == 255:
        g[i] -= 1
        g[j] += 1
    else:
        raise ValueError("Only extreme values 0 or 255 are supported")
    return g


def _scenario_group_for_mode(s: Scenario, pair_mode: tuple[int, int] | None) -> np.ndarray:
    if not s.perturb:
        return _base_group(s.value)
    if pair_mode is None:
        raise ValueError("pair_mode is required when perturb=True")
    return _apply_mode_pattern(s.value, pair_mode)


def _moduli_for_group(group: np.ndarray) -> tuple[int, int]:
    case_id, _s, s1, s2 = _case_layout_for_group(
        int(group[0]),
        int(group[1]),
        int(group[2]),
        int(group[3]),
        e=256,
    )
    if case_id == 1:
        m1 = int(s1 + 1)
        m2 = int(s2 + 1)
    else:
        m1 = int(_modulus_from_partial_sum(s1, e=256))
        m2 = int(_modulus_from_partial_sum(s2, e=256))
    return m1, m2


def _encrypt_with_pair(group: np.ndarray, r1: int, r2: int) -> tuple[int, int, int, int]:
    c = encrypt_block_4pixel(group, key=0, r_pair=(int(r1), int(r2))).astype(np.int64, copy=False)
    return (int(c[0]), int(c[1]), int(c[2]), int(c[3]))


def _enumerate_theoretical_for_mode(group: np.ndarray) -> set[tuple[int, int, int, int]]:
    m1, m2 = _moduli_for_group(group)
    out: set[tuple[int, int, int, int]] = set()
    for r1 in range(m1):
        for r2 in range(m2):
            out.add(_encrypt_with_pair(group, r1, r2))
    return out


def build_theoretical_state_space(report_detail: bool) -> dict[str, object]:
    rep: dict[str, object] = {}
    for s in SCENARIOS:
        mode_blocks: list[dict[str, object]] = []
        union_set: set[tuple[int, int, int, int]] = set()

        modes: Iterable[tuple[int, int] | None]
        if s.perturb:
            modes = PAIR_MODES
        else:
            modes = (None,)

        for pm in modes:
            g = _scenario_group_for_mode(s, pm)
            states = _enumerate_theoretical_for_mode(g)
            union_set |= states
            mode_entry: dict[str, object] = {
                "pair_mode": list(pm) if pm is not None else None,
                "group_pattern": [int(x) for x in g.tolist()],
                "state_count": int(len(states)),
            }
            if report_detail:
                mode_entry["states"] = [list(x) for x in sorted(states)]
            mode_blocks.append(mode_entry)

        scenario_entry: dict[str, object] = {
            "value": int(s.value),
            "perturb": bool(s.perturb),
            "mode_breakdown": mode_blocks,
            "theoretical_unique_ciphertexts": int(len(union_set)),
        }
        if report_detail:
            scenario_entry["theoretical_union_states"] = [list(x) for x in sorted(union_set)]
        rep[s.name] = scenario_entry
    return rep


def _roundtrip_one_sample(s: Scenario, key: int, block_index: int) -> tuple[tuple[int, int, int, int], bool]:
    plain_u8 = np.full((4,), int(s.value), dtype=np.uint8)
    c = spe_encrypt_4px_block(
        plain_u8,
        int(key),
        block_index=int(block_index),
        use_branch_reduced=True,
        enable_extreme_perturb=bool(s.perturb),
    )
    d = spe_decrypt_4px_block(
        c,
        int(key),
        block_index=int(block_index),
        use_branch_reduced=True,
        enable_extreme_perturb=bool(s.perturb),
    )
    c_tup = tuple(int(v) for v in c.astype(np.int64, copy=False).tolist())
    ok = bool(np.array_equal(d, plain_u8))
    return c_tup, ok


def _eval_key_scenario(
    s: Scenario,
    key: int,
    samples_per_key: int,
    group_index: int,
    theoretical_union: set[tuple[int, int, int, int]],
    report_detail: bool,
) -> tuple[dict[str, object], dict[str, object], dict[str, object], dict[str, object]]:
    observed_set: set[tuple[int, int, int, int]] = set()
    non_subset_examples: list[list[int]] = []
    roundtrip_fail_examples: list[dict[str, object]] = []
    roundtrip_ok = 0
    mode01 = 0
    mode23 = 0

    for bi in range(int(samples_per_key)):
        c_tup, ok = _roundtrip_one_sample(s, key, bi)
        observed_set.add(c_tup)
        if c_tup not in theoretical_union and len(non_subset_examples) < 16:
            non_subset_examples.append([int(x) for x in c_tup])
        if ok:
            roundtrip_ok += 1
        elif len(roundtrip_fail_examples) < 16:
            roundtrip_fail_examples.append(
                {
                    "block_index": int(bi),
                    "cipher": [int(x) for x in c_tup],
                }
            )

        if s.perturb:
            pair = _pair_indices_for_extreme(int(key), int(bi), int(group_index))
            if pair == (0, 1):
                mode01 += 1
            elif pair == (2, 3):
                mode23 += 1
            else:
                raise RuntimeError(f"Unexpected pair mode: {pair}")

    observed_subset = all(x in theoretical_union for x in observed_set)
    coverage = float(len(observed_set) / max(len(theoretical_union), 1))
    roundtrip_rate = float(roundtrip_ok / max(int(samples_per_key), 1))

    empirical = {
        "observed_unique_ciphertexts": int(len(observed_set)),
        "theoretical_unique_ciphertexts": int(len(theoretical_union)),
        "observed_subset_theoretical": bool(observed_subset),
        "coverage_ratio_observed_over_theoretical": coverage,
        "roundtrip_exact_rate": roundtrip_rate,
    }
    mode_cov = {
        "mode_01_count": int(mode01),
        "mode_23_count": int(mode23),
        "mode_01_ratio": float(mode01 / max(int(samples_per_key), 1)),
        "mode_23_ratio": float(mode23 / max(int(samples_per_key), 1)),
    }
    failures = {
        "roundtrip_fail_count": int(int(samples_per_key) - int(roundtrip_ok)),
    }
    detail: dict[str, object] = {}
    if report_detail:
        detail["observed_ciphertexts"] = [list(x) for x in sorted(observed_set)]
        detail["non_subset_examples"] = non_subset_examples
        detail["roundtrip_fail_examples"] = roundtrip_fail_examples

    return empirical, mode_cov, failures, detail


def _iter_keys(key_mode: str, key: int, keys_start: int, keys_end: int) -> list[int]:
    if key_mode == "single":
        return [int(key)]
    if keys_end < keys_start:
        raise ValueError("keys_end must be >= keys_start")
    return list(range(int(keys_start), int(keys_end) + 1))


def _load_image_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _count_extreme_groups_one_image(img: np.ndarray, block_size: int) -> dict[str, object]:
    h, w, _c = img.shape
    b = int(block_size)
    nbh = (h + b - 1) // b
    nbw = (w + b - 1) // b
    total_groups = 0
    all_zero = 0
    all_255 = 0

    for ch in range(3):
        for by in range(nbh):
            y0 = by * b
            y1 = min(y0 + b, h)
            for bx in range(nbw):
                x0 = bx * b
                x1 = min(x0 + b, w)
                flat = img[y0:y1, x0:x1, ch].reshape(-1)
                n4, _n3, _nf = _hybrid_plan_4px(int(flat.size))
                if n4 <= 0:
                    continue
                groups = flat[:n4].reshape(-1, 4)
                total_groups += int(groups.shape[0])
                all_zero += int(np.all(groups == 0, axis=1).sum())
                all_255 += int(np.all(groups == 255, axis=1).sum())

    return {
        "total_4px_groups": int(total_groups),
        "all_zero_groups": int(all_zero),
        "all_255_groups": int(all_255),
        "all_zero_rate": float(all_zero / max(total_groups, 1)),
        "all_255_rate": float(all_255 / max(total_groups, 1)),
        "all_extreme_rate": float((all_zero + all_255) / max(total_groups, 1)),
    }


def analyze_benchmark_impact(benchmark_dir: Path, block_size: int) -> dict[str, object]:
    files: list[Path] = []
    for pat in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"):
        files.extend(sorted(benchmark_dir.glob(pat)))
    files = sorted(set(files))
    items: list[dict[str, object]] = []

    sum_total = 0
    sum_zero = 0
    sum_255 = 0

    for p in files:
        img = _load_image_rgb(p)
        s = _count_extreme_groups_one_image(img, block_size)
        item = {
            "image": str(p),
            "shape": [int(x) for x in img.shape],
            **s,
        }
        items.append(item)
        sum_total += int(s["total_4px_groups"])
        sum_zero += int(s["all_zero_groups"])
        sum_255 += int(s["all_255_groups"])

    summary = {
        "benchmark_dir": str(benchmark_dir),
        "block_size": int(block_size),
        "num_images": int(len(items)),
        "total_4px_groups": int(sum_total),
        "all_zero_groups": int(sum_zero),
        "all_255_groups": int(sum_255),
        "all_zero_rate": float(sum_zero / max(sum_total, 1)),
        "all_255_rate": float(sum_255 / max(sum_total, 1)),
        "all_extreme_rate": float((sum_zero + sum_255) / max(sum_total, 1)),
        "images": items,
    }
    return summary


def _write_csv_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "scenario",
        "value",
        "perturb",
        "key",
        "samples_per_key",
        "theoretical_unique_ciphertexts",
        "observed_unique_ciphertexts",
        "coverage_ratio_observed_over_theoretical",
        "observed_subset_theoretical",
        "roundtrip_exact_rate",
        "roundtrip_fail_count",
        "mode_01_count",
        "mode_23_count",
        "mode_01_ratio",
        "mode_23_ratio",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("out/validate_extreme_group"))
    ap.add_argument("--key-mode", choices=["single", "all"], default="all")
    ap.add_argument("--key", type=int, default=137, help="Used only when --key-mode=single")
    ap.add_argument("--keys-start", type=int, default=1)
    ap.add_argument("--keys-end", type=int, default=255)
    ap.add_argument("--samples-per-key", type=int, default=100000)
    ap.add_argument("--group-index", type=int, default=0)
    ap.add_argument("--report-detail", action="store_true")
    ap.add_argument("--report-csv", type=Path, default=None)
    ap.add_argument("--benchmark-dir", type=Path, default=Path("images"))
    ap.add_argument("--benchmark-block-size", type=int, default=64)
    # backward compatibility
    ap.add_argument("--samples", type=int, default=None, help="Deprecated alias of --samples-per-key")
    args = ap.parse_args()

    if args.samples is not None:
        args.samples_per_key = int(args.samples)

    keys = _iter_keys(args.key_mode, args.key, args.keys_start, args.keys_end)
    if len(keys) == 0:
        raise ValueError("No keys selected")
    if args.samples_per_key <= 0:
        raise ValueError("samples_per_key must be positive")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    theoretical = build_theoretical_state_space(report_detail=args.report_detail)
    theoretical_sets: dict[str, set[tuple[int, int, int, int]]] = {}
    for s in SCENARIOS:
        union_states = set()
        mode_entries = theoretical[s.name]["mode_breakdown"]  # type: ignore[index]
        for m in mode_entries:  # type: ignore[assignment]
            states = m.get("states") if args.report_detail else None
            if states is not None:
                for st in states:
                    union_states.add(tuple(int(x) for x in st))
            else:
                # rebuild from mode pattern when detail is off
                pm = m["pair_mode"]  # type: ignore[index]
                pair_mode = tuple(pm) if pm is not None else None
                g = _scenario_group_for_mode(s, pair_mode)
                union_states |= _enumerate_theoretical_for_mode(g)
        theoretical_sets[s.name] = union_states

    empirical_coverage_by_key: dict[str, dict[str, object]] = {s.name: {} for s in SCENARIOS}
    mode_coverage_by_key: dict[str, dict[str, object]] = {s.name: {} for s in SCENARIOS}
    roundtrip_failures_by_key: dict[str, dict[str, object]] = {s.name: {} for s in SCENARIOS}
    csv_rows: list[dict[str, object]] = []

    total_fail = 0
    total_non_subset = 0

    for ki, key in enumerate(keys, start=1):
        print(f"[progress] key {ki}/{len(keys)} = {key}")
        for s in SCENARIOS:
            empirical, mode_cov, failures, detail = _eval_key_scenario(
                s=s,
                key=int(key),
                samples_per_key=int(args.samples_per_key),
                group_index=int(args.group_index),
                theoretical_union=theoretical_sets[s.name],
                report_detail=bool(args.report_detail),
            )
            key_str = str(int(key))

            entry_emp = dict(empirical)
            if args.report_detail:
                entry_emp.update(detail)
            empirical_coverage_by_key[s.name][key_str] = entry_emp
            mode_coverage_by_key[s.name][key_str] = mode_cov
            roundtrip_failures_by_key[s.name][key_str] = failures

            total_fail += int(failures["roundtrip_fail_count"])
            if not bool(empirical["observed_subset_theoretical"]):
                total_non_subset += 1

            csv_rows.append(
                {
                    "scenario": s.name,
                    "value": int(s.value),
                    "perturb": bool(s.perturb),
                    "key": int(key),
                    "samples_per_key": int(args.samples_per_key),
                    "theoretical_unique_ciphertexts": int(empirical["theoretical_unique_ciphertexts"]),
                    "observed_unique_ciphertexts": int(empirical["observed_unique_ciphertexts"]),
                    "coverage_ratio_observed_over_theoretical": float(
                        empirical["coverage_ratio_observed_over_theoretical"]
                    ),
                    "observed_subset_theoretical": bool(empirical["observed_subset_theoretical"]),
                    "roundtrip_exact_rate": float(empirical["roundtrip_exact_rate"]),
                    "roundtrip_fail_count": int(failures["roundtrip_fail_count"]),
                    "mode_01_count": int(mode_cov["mode_01_count"]),
                    "mode_23_count": int(mode_cov["mode_23_count"]),
                    "mode_01_ratio": float(mode_cov["mode_01_ratio"]),
                    "mode_23_ratio": float(mode_cov["mode_23_ratio"]),
                }
            )

    bench = analyze_benchmark_impact(args.benchmark_dir, args.benchmark_block_size)

    # aggregate summary
    scenario_summary: dict[str, object] = {}
    for s in SCENARIOS:
        vals = list(empirical_coverage_by_key[s.name].values())
        cover = [float(v["coverage_ratio_observed_over_theoretical"]) for v in vals]
        rrate = [float(v["roundtrip_exact_rate"]) for v in vals]
        subset_ok = [bool(v["observed_subset_theoretical"]) for v in vals]
        scenario_summary[s.name] = {
            "num_keys": int(len(vals)),
            "coverage_ratio_min": float(min(cover) if cover else 0.0),
            "coverage_ratio_mean": float(np.mean(cover) if cover else 0.0),
            "coverage_ratio_max": float(max(cover) if cover else 0.0),
            "roundtrip_exact_rate_min": float(min(rrate) if rrate else 0.0),
            "roundtrip_exact_rate_mean": float(np.mean(rrate) if rrate else 0.0),
            "roundtrip_exact_rate_max": float(max(rrate) if rrate else 0.0),
            "all_keys_subset_theoretical": bool(all(subset_ok)),
        }

    t1 = time.perf_counter()
    aggregate_summary = {
        "key_mode": args.key_mode,
        "keys_start": int(min(keys)),
        "keys_end": int(max(keys)),
        "num_keys": int(len(keys)),
        "samples_per_key": int(args.samples_per_key),
        "group_index": int(args.group_index),
        "total_roundtrip_failures": int(total_fail),
        "total_non_subset_cases": int(total_non_subset),
        "scenario_summary": scenario_summary,
        "acceptance": {
            "all_roundtrip_exact_rate_is_1": bool(total_fail == 0),
            "all_observed_subset_theoretical": bool(total_non_subset == 0),
            "all_zero_theoretical_is_1": bool(
                theoretical["value_0_without_perturb"]["theoretical_unique_ciphertexts"] == 1  # type: ignore[index]
                and theoretical["value_0_with_perturb"]["theoretical_unique_ciphertexts"] == 1  # type: ignore[index]
            ),
            "all_255_with_perturb_theoretical_is_16": bool(
                theoretical["value_255_with_perturb"]["theoretical_unique_ciphertexts"] == 16  # type: ignore[index]
            ),
        },
        "runtime_seconds": float(t1 - t0),
    }

    out = {
        "theoretical_state_space": theoretical,
        "empirical_coverage_by_key": empirical_coverage_by_key,
        "mode_coverage_by_key": mode_coverage_by_key,
        "roundtrip_failures_by_key": roundtrip_failures_by_key,
        "dataset_impact": bench,
        "aggregate_summary": aggregate_summary,
    }

    out_json = args.out_dir / "extreme_group_perturb_report.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    if args.report_csv is not None:
        _write_csv_rows(args.report_csv, csv_rows)
        print(f"[saved] {args.report_csv}")

    print(json.dumps(aggregate_summary, indent=2, ensure_ascii=False))
    print(f"[saved] {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
