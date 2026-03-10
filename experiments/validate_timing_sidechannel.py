"""Timing-side-channel style comparison: branch-heavy vs branch-reduced kernel.

Reports:
- mean/std timing under extreme inputs and random inputs
- Welch's t-test p-value
- variance ratio (extreme / random)
- throughput (MPixels/s)
- optional CPU branch counters (if Linux `perf` is available)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from fourpixel_tpe.spe_core import (
    _case_layout_for_group,
    _derive_group_pair_keys,
    _encrypt_groups4_branch_reduced,
    _modulus_from_partial_sum,
    encrypt_block_4pixel,
)


def _encrypt_groups_branchy(groups: np.ndarray, key: int, block_index: int) -> np.ndarray:
    out = np.empty_like(groups, dtype=np.int64)
    for gi in range(groups.shape[0]):
        case_id, _s, s1, s2 = _case_layout_for_group(*groups[gi], e=256)
        if case_id == 1:
            m1 = s1 + 1
            m2 = s2 + 1
        else:
            m1 = _modulus_from_partial_sum(s1, e=256)
            m2 = _modulus_from_partial_sum(s2, e=256)
        r_pair = _derive_group_pair_keys(m1, m2, key, block_index, gi)
        out[gi] = encrypt_block_4pixel(groups[gi], key, r_pair=r_pair)
    return out


def _bench(
    fn,
    groups: np.ndarray,
    key: int,
    repeats: int,
) -> np.ndarray:
    ts = np.empty(repeats, dtype=np.float64)
    for i in range(repeats):
        t0 = time.perf_counter_ns()
        _ = fn(groups, key, i)
        dt = (time.perf_counter_ns() - t0) / 1e6
        ts[i] = dt
    return ts


def _welch_t_pvalue(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    x = x.astype(np.float64, copy=False)
    y = y.astype(np.float64, copy=False)
    n1 = x.size
    n2 = y.size
    if n1 < 2 or n2 < 2:
        return 0.0, 1.0, 1.0

    m1 = float(np.mean(x))
    m2 = float(np.mean(y))
    v1 = float(np.var(x, ddof=1))
    v2 = float(np.var(y, ddof=1))
    denom = math.sqrt(max(v1 / n1 + v2 / n2, 1e-30))
    t_stat = (m1 - m2) / denom

    num = (v1 / n1 + v2 / n2) ** 2
    den = ((v1 / n1) ** 2) / max(n1 - 1, 1) + ((v2 / n2) ** 2) / max(n2 - 1, 1)
    dof = num / max(den, 1e-30)

    # Try Student's t CDF from scipy if available; else use normal approximation.
    p_val = None
    try:
        from scipy.stats import t as t_dist  # type: ignore

        p_val = float(2.0 * t_dist.sf(abs(t_stat), dof))
    except Exception:
        p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))

    return float(t_stat), float(p_val), float(dof)


def _safe_float_token(tok: str) -> float | None:
    t = tok.strip().replace(",", "")
    if not t or "<not" in t.lower():
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _collect_perf_stat(
    script_path: Path,
    kernel: str,
    input_kind: str,
    groups: int,
    key: int,
    seed: int,
) -> dict[str, float | str | bool]:
    if shutil.which("perf") is None:
        return {"available": False, "reason": "perf_not_found"}

    cmd = [
        "perf",
        "stat",
        "-x,",
        "-e",
        "branches,branch-misses",
        sys.executable,
        str(script_path),
        "--_perf-helper",
        kernel,
        "--_input-kind",
        input_kind,
        "--groups",
        str(groups),
        "--key",
        str(key),
        "--seed",
        str(seed),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {
            "available": False,
            "reason": "perf_failed",
            "returncode": float(proc.returncode),
        }

    out = {}
    for line in proc.stderr.splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 3:
            continue
        val = _safe_float_token(cols[0])
        event = cols[2]
        if val is None:
            continue
        if event == "branches":
            out["branches"] = float(val)
        elif event == "branch-misses":
            out["branch_misses"] = float(val)
    if "branches" in out and out["branches"] > 0:
        out["branch_miss_rate"] = float(out.get("branch_misses", 0.0) / out["branches"])
    out["available"] = True
    return out


def summarize(name: str, t_ext: np.ndarray, t_rnd: np.ndarray, n_groups: int) -> dict[str, float]:
    t_stat, p_val, dof = _welch_t_pvalue(t_ext, t_rnd)
    var_ratio = float(np.var(t_ext, ddof=1) / max(np.var(t_rnd, ddof=1), 1e-12))
    ext_mean = float(np.mean(t_ext))
    rnd_mean = float(np.mean(t_rnd))
    pix = float(n_groups * 4)
    ext_tp = pix / max(ext_mean * 1e-3, 1e-12) / 1e6
    rnd_tp = pix / max(rnd_mean * 1e-3, 1e-12) / 1e6
    return {
        "kernel": name,
        "extreme_mean_ms": ext_mean,
        "extreme_std_ms": float(np.std(t_ext, ddof=1)),
        "random_mean_ms": rnd_mean,
        "random_std_ms": float(np.std(t_rnd, ddof=1)),
        "welch_t": float(t_stat),
        "welch_pvalue": float(p_val),
        "welch_dof": float(dof),
        "variance_ratio_extreme_over_random": var_ratio,
        "mean_gap_ms": float(ext_mean - rnd_mean),
        "throughput_extreme_mpix_s": float(ext_tp),
        "throughput_random_mpix_s": float(rnd_tp),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("out/validate_timing"))
    ap.add_argument("--groups", type=int, default=4096)
    ap.add_argument("--repeats", type=int, default=80)
    ap.add_argument("--key", type=int, default=137)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--collect-perf", action="store_true", help="Collect branch counters via Linux perf if available")
    ap.add_argument("--_perf-helper", choices=["branchy", "branch_reduced"], default=None)
    ap.add_argument("--_input-kind", choices=["extreme", "random"], default="random")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    n = int(args.groups)
    extreme = np.zeros((n, 4), dtype=np.int64)
    extreme[n // 2 :, :] = 255
    random_g = rng.integers(0, 256, size=(n, 4), dtype=np.int64)

    if args._perf_helper is not None:
        groups = extreme if args._input_kind == "extreme" else random_g
        if args._perf_helper == "branchy":
            _ = _encrypt_groups_branchy(groups, args.key, 0)
        else:
            _ = _encrypt_groups4_branch_reduced(groups, args.key, 0)
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Correctness guard: branch-reduced output must match branch-heavy reference.
    ref_rnd = _encrypt_groups_branchy(random_g, args.key, 0)
    new_rnd = _encrypt_groups4_branch_reduced(random_g, args.key, 0)
    if not np.array_equal(ref_rnd, new_rnd):
        raise RuntimeError("branch-reduced kernel mismatch on random input")
    ref_ext = _encrypt_groups_branchy(extreme, args.key, 0)
    new_ext = _encrypt_groups4_branch_reduced(extreme, args.key, 0)
    if not np.array_equal(ref_ext, new_ext):
        raise RuntimeError("branch-reduced kernel mismatch on extreme input")

    t_ext_branchy = _bench(_encrypt_groups_branchy, extreme, args.key, args.repeats)
    t_rnd_branchy = _bench(_encrypt_groups_branchy, random_g, args.key, args.repeats)

    t_ext_br = _bench(_encrypt_groups4_branch_reduced, extreme, args.key, args.repeats)
    t_rnd_br = _bench(_encrypt_groups4_branch_reduced, random_g, args.key, args.repeats)

    rep = {
        "branchy": summarize("branchy", t_ext_branchy, t_rnd_branchy, n),
        "branch_reduced": summarize("branch_reduced", t_ext_br, t_rnd_br, n),
    }

    # simple risk-delta indicator (smaller absolute mean gap is better)
    rep["delta"] = {
        "abs_mean_gap_branchy_ms": abs(rep["branchy"]["mean_gap_ms"]),
        "abs_mean_gap_branch_reduced_ms": abs(rep["branch_reduced"]["mean_gap_ms"]),
        "gap_reduction_ratio": (
            abs(rep["branch_reduced"]["mean_gap_ms"]) / max(abs(rep["branchy"]["mean_gap_ms"]), 1e-12)
        ),
    }
    rep["throughput_delta"] = {
        "branchy_random_mpix_s": rep["branchy"]["throughput_random_mpix_s"],
        "branch_reduced_random_mpix_s": rep["branch_reduced"]["throughput_random_mpix_s"],
        "speedup_random": (
            rep["branch_reduced"]["throughput_random_mpix_s"]
            / max(rep["branchy"]["throughput_random_mpix_s"], 1e-12)
        ),
    }

    if args.collect_perf:
        script = Path(__file__).resolve()
        rep["perf"] = {
            "branchy_random": _collect_perf_stat(script, "branchy", "random", n, args.key, args.seed),
            "branch_reduced_random": _collect_perf_stat(script, "branch_reduced", "random", n, args.key, args.seed),
            "branchy_extreme": _collect_perf_stat(script, "branchy", "extreme", n, args.key, args.seed),
            "branch_reduced_extreme": _collect_perf_stat(script, "branch_reduced", "extreme", n, args.key, args.seed),
        }

    with (args.out_dir / "timing_sidechannel_report.json").open("w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)

    print(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"[saved] {args.out_dir / 'timing_sidechannel_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
