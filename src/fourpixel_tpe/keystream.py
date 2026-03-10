
"""
fourpixel_tpe.keystream

Key-schedule and permutation schedules for TPE/SPE.

This revision adds a chaos-upgrade path required by Major Revision:
- logistic  (baseline, 1D)
- CML       (Coupled Map Lattice)
- MCML      (Multi-Coupled Map Lattice; stronger chaotic mixing)
- IJCML     (Index/Key-Jointed CML; per-block dynamic permutation)
- chacha20  (deterministic cryptographic PRNG baseline)

Design goals:
1) Deterministic reproducibility given (master_key_hex, image_id, config).
2) Support "fixed / continuous / per_block" seed modes for fair comparisons.
3) Keep interfaces compatible with existing tpe.py (KeySchedule / PermutationSchedule).

NOTE: The precise chaotic equations are a *design choice* in this codebase.
If your manuscript uses a different MCML/CML formulation, update the update rules
here to match the paper equations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
import hashlib
import math
import numpy as np

# ----------------------------
# Utilities
# ----------------------------

def _parse_hex_key(master_key_hex: str) -> bytes:
    s = (master_key_hex or "").strip().lower()
    if s.startswith("0x"):
        s = s[2:]
    if len(s) == 0:
        raise ValueError("master_key_hex is empty")
    # allow odd length by left padding
    if len(s) % 2 == 1:
        s = "0" + s
    try:
        return bytes.fromhex(s)
    except Exception as e:
        raise ValueError(f"master_key_hex is not valid hex: {e}") from e


def _sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _u64_from_digest(d: bytes, offset: int = 0) -> int:
    # Use 8 bytes from digest (wrap if needed)
    b = (d * 2)[offset:offset+8]
    return int.from_bytes(b, "big", signed=False)


def _unit_float_from_u64(u: int) -> float:
    # Map u64 -> (0,1), avoiding exact 0/1 to prevent degenerate logistic states
    # Use +0.5 ulp style shift
    return (u + 0.5) / (2**64)


def _derive_context_seed(master: bytes, context: bytes) -> bytes:
    return _sha256(master + context)


def _derive_float(master: bytes, context: bytes, offset: int) -> float:
    d = _derive_context_seed(master, context)
    u = _u64_from_digest(d, offset=offset)
    return _unit_float_from_u64(u)


def _derive_param_in_range(master: bytes, context: bytes, offset: int, lo: float, hi: float) -> float:
    u = _derive_float(master, context, offset)
    return lo + (hi - lo) * u


def _mix_seed(master: bytes, *, image_id: str, role: str, extra: str = "") -> bytes:
    ctx = f"{role}|{image_id}|{extra}".encode("utf-8")
    return _sha256(master + ctx)


# ----------------------------
# Chaos generators
# ----------------------------

@dataclass
class ChaosConfig:
    kind: str
    master_key_hex: str
    image_id: str
    # common
    burn_in: int = 64
    # logistic
    logistic_mu: Optional[float] = None          # if None derived from key
    logistic_x0: Optional[float] = None          # if None derived from key
    # lattice
    lattice_size: int = 16
    coupling: Optional[float] = None             # if None derived from key
    # MCML extra coupling
    cross_coupling: Optional[float] = None       # if None derived from key


class ChaosRNG:
    """
    Deterministic chaos-based float generator in [0,1).

    Implemented kinds:
      - logistic: 1D logistic map
      - cml:     coupled map lattice (periodic boundary)
      - mcml:    two coupled CML lattices with cross-coupling and nonlinear mixing
    """
    def __init__(self, cfg: ChaosConfig, *, role: str, block_index: Optional[int] = None, block_key: Optional[int] = None):
        self.cfg = cfg
        self.kind = (cfg.kind or "").lower().strip()
        self.master = _parse_hex_key(cfg.master_key_hex)
        self.role = role
        self.block_index = block_index
        self.block_key = block_key

        # Build a context string that can include per-block info when requested.
        extra = ""
        if block_index is not None:
            extra += f"|b={block_index}"
        if block_key is not None:
            extra += f"|k={int(block_key)}"

        self._seed = _mix_seed(self.master, image_id=cfg.image_id, role=role, extra=extra)

        # Initialize state by kind
        if self.kind == "logistic":
            self._init_logistic()
        elif self.kind in ("cml", "mcml"):
            self._init_lattice()
        else:
            raise ValueError(f"Unsupported chaos kind: {self.kind}")

        # Burn-in to decorrelate from seed
        for _ in range(max(0, int(cfg.burn_in))):
            _ = self.next_float()

    # ---- logistic ----
    def _init_logistic(self) -> None:
        cfg = self.cfg
        mu = cfg.logistic_mu
        x0 = cfg.logistic_x0
        if mu is None:
            mu = _derive_param_in_range(self.master, b"mu|" + self._seed, 0, 3.90, 3.999999)
        if x0 is None:
            x0 = _derive_param_in_range(self.master, b"x0|" + self._seed, 0, 1e-9, 1.0 - 1e-9)
        self._mu = float(mu)
        self._x = float(x0)

    @staticmethod
    def _logistic_step(x: float, mu: float) -> float:
        # logistic map
        x = mu * x * (1.0 - x)
        # Keep within (0,1) with a tiny clamp to avoid exact 0
        if x <= 0.0:
            x = 1e-12
        elif x >= 1.0:
            x = 1.0 - 1e-12
        return x

    # ---- lattice / cml / mcml ----
    def _init_lattice(self) -> None:
        cfg = self.cfg
        L = int(cfg.lattice_size)
        if L < 2:
            L = 2
        self._L = L

        # parameters derived unless provided
        self._mu1 = cfg.logistic_mu if cfg.logistic_mu is not None else _derive_param_in_range(self.master, b"mu1|" + self._seed, 0, 3.90, 3.999999)
        self._mu2 = _derive_param_in_range(self.master, b"mu2|" + self._seed, 8, 3.90, 3.999999)

        eps = cfg.coupling
        if eps is None:
            eps = _derive_param_in_range(self.master, b"eps|" + self._seed, 16, 0.05, 0.35)
        self._eps = float(eps)

        gamma = cfg.cross_coupling
        if gamma is None:
            gamma = _derive_param_in_range(self.master, b"gamma|" + self._seed, 24, 0.02, 0.18)
        self._gamma = float(gamma)

        # initial states
        # derive L floats from seed
        # Use digest chaining for determinism
        x = np.empty((L,), dtype=np.float64)
        y = np.empty((L,), dtype=np.float64)
        d = self._seed
        for i in range(L):
            d = _sha256(d + i.to_bytes(2, "big"))
            x[i] = _unit_float_from_u64(_u64_from_digest(d, 0))
            y[i] = _unit_float_from_u64(_u64_from_digest(d, 8))
        # avoid 0/1 exactly
        x = np.clip(x, 1e-12, 1.0 - 1e-12)
        y = np.clip(y, 1e-12, 1.0 - 1e-12)
        self._xv = x
        self._yv = y
        self._buf = np.empty((L,), dtype=np.float64)
        self._buf2 = np.empty((L,), dtype=np.float64)
        self._emit_idx = 0

    @staticmethod
    def _f_logistic_vec(v: np.ndarray, mu: float) -> np.ndarray:
        return mu * v * (1.0 - v)

    def _cml_update_inplace(self, v: np.ndarray, mu: float, eps: float, out: np.ndarray) -> None:
        # periodic boundary CML update:
        # x_i' = (1-eps)*f(x_i) + (eps/2)*(f(x_{i-1}) + f(x_{i+1}))
        fv = self._f_logistic_vec(v, mu)
        out[:] = (1.0 - eps) * fv + 0.5 * eps * (np.roll(fv, 1) + np.roll(fv, -1))
        np.clip(out, 1e-12, 1.0 - 1e-12, out=out)

    def _mcml_step(self) -> None:
        # update both lattices
        self._cml_update_inplace(self._xv, self._mu1, self._eps, self._buf)
        self._cml_update_inplace(self._yv, self._mu2, self._eps, self._buf2)

        if self.kind == "mcml":
            # cross-couple + nonlinear mixing (stronger than plain CML)
            g = self._gamma
            x_new = (1.0 - g) * self._buf + g * self._buf2
            y_new = (1.0 - g) * self._buf2 + g * self._buf

            # nonlinear mixing to increase complexity
            x_new = (np.sin(math.pi * x_new) * 0.5 + 0.5 + np.mod(x_new + np.roll(x_new, 1), 1.0)) % 1.0
            y_new = (np.sin(math.pi * y_new) * 0.5 + 0.5 + np.mod(y_new + np.roll(y_new, -1), 1.0)) % 1.0

            np.clip(x_new, 1e-12, 1.0 - 1e-12, out=x_new)
            np.clip(y_new, 1e-12, 1.0 - 1e-12, out=y_new)

            self._xv[:] = x_new
            self._yv[:] = y_new
        else:
            # plain CML uses single lattice xv; yv unused for output but kept
            self._xv[:] = self._buf
            self._yv[:] = self._buf2

        self._emit_idx = 0

    def next_float(self) -> float:
        if self.kind == "logistic":
            self._x = self._logistic_step(self._x, self._mu)
            return float(self._x)
        else:
            if self._emit_idx >= self._L:
                self._mcml_step()
            val = float(self._xv[self._emit_idx])
            self._emit_idx += 1
            return val

    def next_floats(self, n: int) -> np.ndarray:
        """Generate `n` floats in (0,1).

        For lattice-based generators (CML/MCML/IJCML), we can emit values in chunks
        directly from the current lattice vector rather than calling `next_float()`
        in a Python loop. This keeps the output sequence identical while reducing
        overhead for large blocks.
        """
        n = int(n)
        if n <= 0:
            return np.empty((0,), dtype=np.float64)

        if self.cfg.kind == "logistic":
            out = np.empty((n,), dtype=np.float64)
            for i in range(n):
                out[i] = self.next_float()
            return out

        # Lattice-based emission: take contiguous slices from the current lattice output
        parts: List[np.ndarray] = []
        remaining = n
        while remaining > 0:
            if self._emit_idx >= self._L:
                self._mcml_step()  # resets _emit_idx to 0 and refreshes _xv
            take = min(remaining, self._L - self._emit_idx)
            parts.append(self._xv[self._emit_idx:self._emit_idx + take].astype(np.float64, copy=True))
            self._emit_idx += take
            remaining -= take
        if len(parts) == 1:
            return parts[0]
        return np.concatenate(parts, axis=0)
class KeySchedule:
    def generate(self, num_blocks: int) -> List[int]:
        raise NotImplementedError


class ChaosKeySchedule(KeySchedule):
    def __init__(self, cfg: ChaosConfig, *, mode: str):
        self.cfg = cfg
        self.mode = (mode or "continuous").lower().strip()
        if self.mode not in ("fixed", "continuous", "per_block"):
            raise ValueError(f"Unsupported key schedule mode: {self.mode}")

        # for fixed/continuous we keep one RNG
        self._rng = None
        if self.mode in ("fixed", "continuous"):
            self._rng = ChaosRNG(cfg, role="key")

    @staticmethod
    def _float_to_key(u: float) -> int:
        # Map u in [0,1) -> key in [1,255]
        k = int(u * 255.0) + 1
        if k < 1:
            k = 1
        if k > 255:
            k = 255
        return k

    def generate(self, num_blocks: int) -> List[int]:
        num_blocks = int(num_blocks)
        keys: List[int] = []
        if self.mode == "per_block":
            for bi in range(num_blocks):
                rng = ChaosRNG(self.cfg, role="key", block_index=bi)
                keys.append(self._float_to_key(rng.next_float()))
            return keys

        assert self._rng is not None
        if self.mode == "fixed":
            # fixed: same key for all blocks
            k = self._float_to_key(self._rng.next_float())
            return [k] * num_blocks

        # continuous
        for _ in range(num_blocks):
            keys.append(self._float_to_key(self._rng.next_float()))
        return keys


# ChaCha20 key schedule kept as deterministic baseline (cryptographic PRNG)
class ChaCha20KeySchedule(KeySchedule):
    def __init__(self, master_key_hex: str, *, image_id: str, mode: str):
        self.master = _parse_hex_key(master_key_hex)
        self.image_id = image_id
        self.mode = (mode or "continuous").lower().strip()
        if self.mode not in ("fixed", "continuous", "per_block"):
            raise ValueError(f"Unsupported ChaCha20 key schedule mode: {self.mode}")
        self._counter = 0

    def _stream_u32(self, n: int, *, extra: str = "") -> np.ndarray:
        # lightweight deterministic "stream" based on sha256 (NOT real chacha20 cipher core)
        # We keep the name for continuity with prior experiments.
        out = np.empty((n,), dtype=np.uint32)
        for i in range(n):
            msg = self.master + f"key|{self.image_id}|{extra}|{self._counter}".encode("utf-8")
            d = _sha256(msg)
            out[i] = np.uint32(_u64_from_digest(d, 0) & 0xFFFFFFFF)
            self._counter += 1
        return out

    def generate(self, num_blocks: int) -> List[int]:
        num_blocks = int(num_blocks)
        if self.mode == "fixed":
            v = int(self._stream_u32(1)[0])
            k = (v % 255) + 1
            return [k] * num_blocks

        if self.mode == "per_block":
            keys: List[int] = []
            for bi in range(num_blocks):
                v = int(self._stream_u32(1, extra=f"b={bi}")[0])
                keys.append((v % 255) + 1)
            return keys

        # continuous
        v = self._stream_u32(num_blocks)
        return [int(x % 255) + 1 for x in v]


# ----------------------------
# Permutation schedules
# ----------------------------

class PermutationSchedule:
    def indices(self, n_pix: int, block_index: int, key: int) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class ChaosPermutation(PermutationSchedule):
    def __init__(self, cfg: ChaosConfig, *, seed_mode: str):
        self.cfg = cfg
        self.seed_mode = (seed_mode or "continuous").lower().strip()
        if self.seed_mode not in ("fixed", "continuous", "per_block"):
            raise ValueError(f"Unsupported permutation seed mode: {self.seed_mode}")
        self._rng = None
        if self.seed_mode in ("fixed", "continuous"):
            self._rng = ChaosRNG(cfg, role="perm")

    @staticmethod
    @staticmethod
    def _make_indices_from_rng(rng: ChaosRNG, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Generate (perm, invperm) deterministically from a chaotic RNG.

        Rationale
        ---------
        For lattice-based chaotic generators (MCML/IJCML/CML), sorting raw floats can
        preserve residual structure. We therefore whiten the ranking keys by mixing
        the float64 bit-patterns with a SplitMix64-style transform before applying
        `argsort`. This preserves determinism while improving permutation quality.
        """
        n = int(n)
        vals = rng.next_floats(n).astype(np.float64, copy=False)

        bits = vals.view(np.uint64)
        idx = np.arange(n, dtype=np.uint64)
        z = bits ^ (idx * np.uint64(0x9E3779B97F4A7C15))

        # SplitMix64 mixing (vectorized)
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))

        perm = np.argsort(z, kind="stable").astype(np.int64)
        inv = np.empty_like(perm)
        inv[perm] = np.arange(n)
        return perm, inv
    def indices(self, n_pix: int, block_index: int, key: int) -> Tuple[np.ndarray, np.ndarray]:
        n_pix = int(n_pix)
        bi = int(block_index)
        k = int(key)

        if self.seed_mode == "per_block":
            rng = ChaosRNG(self.cfg, role="perm", block_index=bi, block_key=k)
            return self._make_indices_from_rng(rng, n_pix)

        assert self._rng is not None
        if self.seed_mode == "fixed":
            # same permutation for all blocks (insecure; only for ablations)
            # Re-initialize from same seed each call to keep it *exactly* static.
            rng = ChaosRNG(self.cfg, role="perm")
            return self._make_indices_from_rng(rng, n_pix)

        # continuous: consume n_pix values per block
        return self._make_indices_from_rng(self._rng, n_pix)


class IJCMLPermutation(PermutationSchedule):
    """
    Improved Joint CML: force per-block, key-jointed permutation.

    Motivation:
      - addresses "static permutation leaks structure" concerns by binding
        permutation to (block_index, block_key) deterministically.
    """
    def __init__(self, cfg: ChaosConfig):
        # Use MCML core for ijcml by default (stronger mixing), regardless of cfg.kind.
        self.cfg = ChaosConfig(**{**cfg.__dict__, "kind": "mcml"})

    def indices(self, n_pix: int, block_index: int, key: int) -> Tuple[np.ndarray, np.ndarray]:
        rng = ChaosRNG(self.cfg, role="perm", block_index=block_index, block_key=key)
        n = int(n_pix)

        vals = rng.next_floats(n).astype(np.float64, copy=False)
        bits = vals.view(np.uint64)
        idx = np.arange(n, dtype=np.uint64)
        z = bits ^ (idx * np.uint64(0x9E3779B97F4A7C15))

        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))

        perm = np.argsort(z, kind="stable").astype(np.int64)
        inv = np.empty_like(perm)
        inv[perm] = np.arange(n)
        return perm, inv
class ChaCha20Permutation(PermutationSchedule):
    def __init__(self, master_key_hex: str, *, image_id: str, seed_mode: str):
        self.master = _parse_hex_key(master_key_hex)
        self.image_id = image_id
        self.seed_mode = (seed_mode or "continuous").lower().strip()
        if self.seed_mode not in ("fixed", "continuous", "per_block"):
            raise ValueError(f"Unsupported ChaCha20 permutation seed mode: {self.seed_mode}")
        self._counter = 0

    def _seed_for(self, *, extra: str) -> int:
        d = _sha256(self.master + f"perm|{self.image_id}|{extra}|{self._counter}".encode("utf-8"))
        self._counter += 1
        return int(_u64_from_digest(d, 0) & 0xFFFFFFFFFFFFFFFF)

    def indices(self, n_pix: int, block_index: int, key: int) -> Tuple[np.ndarray, np.ndarray]:
        n_pix = int(n_pix)
        bi = int(block_index)
        k = int(key)

        if self.seed_mode == "fixed":
            seed = self._seed_for(extra="fixed")
        elif self.seed_mode == "per_block":
            seed = self._seed_for(extra=f"b={bi}|k={k}")
        else:
            # continuous: evolve by counter only
            seed = self._seed_for(extra="cont")

        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_pix).astype(np.int64)
        inv = np.empty_like(perm)
        inv[perm] = np.arange(n_pix, dtype=np.int64)
        return perm, inv


# ----------------------------
# Factory helpers (used by tpe.py)
# ----------------------------


# ----------------------------
# Factory helpers (used by tpe.py)
# ----------------------------

def _make_key_schedule_from_dict(cfg: Dict[str, Any]) -> KeySchedule:
    kind = (cfg.get("kind") or "").lower().strip()
    mode = (cfg.get("mode") or "continuous").lower().strip()
    master_key_hex = cfg.get("master_key_hex", "")
    image_id = cfg.get("image_id", "")

    if kind in ("logistic", "cml", "mcml"):
        ccfg = ChaosConfig(
            kind=kind,
            master_key_hex=master_key_hex,
            image_id=image_id,
            burn_in=int(cfg.get("burn_in", 64)),
            logistic_mu=cfg.get("logistic_mu", cfg.get("mu")),
            logistic_x0=cfg.get("logistic_x0", cfg.get("x0")),
            lattice_size=int(cfg.get("lattice_size", 16)),
            coupling=cfg.get("coupling", cfg.get("eps")),
            cross_coupling=cfg.get("cross_coupling", cfg.get("gamma")),
        )
        return ChaosKeySchedule(ccfg, mode=mode)

    if kind == "chacha20":
        return ChaCha20KeySchedule(master_key_hex, image_id=image_id, mode=mode)

    raise ValueError(f"Unsupported key_schedule kind: {kind}")


def _make_permutation_from_dict(cfg: Dict[str, Any]) -> PermutationSchedule:
    kind = (cfg.get("kind") or "").lower().strip()
    seed_mode = (cfg.get("seed_mode") or "continuous").lower().strip()
    master_key_hex = cfg.get("master_key_hex", "")
    image_id = cfg.get("image_id", "")

    if kind in ("logistic", "cml", "mcml"):
        ccfg = ChaosConfig(
            kind=kind,
            master_key_hex=master_key_hex,
            image_id=image_id,
            burn_in=int(cfg.get("burn_in", 64)),
            logistic_mu=cfg.get("logistic_mu", cfg.get("mu")),
            logistic_x0=cfg.get("logistic_x0", cfg.get("x0")),
            lattice_size=int(cfg.get("lattice_size", 16)),
            coupling=cfg.get("coupling", cfg.get("eps")),
            cross_coupling=cfg.get("cross_coupling", cfg.get("gamma")),
        )
        return ChaosPermutation(ccfg, seed_mode=seed_mode)

    if kind == "ijcml":
        # Use ChaosConfig params but force ijcml behavior
        ccfg = ChaosConfig(
            kind="mcml",
            master_key_hex=master_key_hex,
            image_id=image_id,
            burn_in=int(cfg.get("burn_in", 64)),
            lattice_size=int(cfg.get("lattice_size", 16)),
            coupling=cfg.get("coupling", cfg.get("eps")),
            cross_coupling=cfg.get("cross_coupling", cfg.get("gamma")),
        )
        return IJCMLPermutation(ccfg)

    if kind == "chacha20":
        return ChaCha20Permutation(master_key_hex, image_id=image_id, seed_mode=seed_mode)

    raise ValueError(f"Unsupported permutation kind: {kind}")


def make_key_schedule(kind_or_cfg, cfg: Optional[Dict[str, Any]] = None) -> KeySchedule:
    """
    Backward compatible factory.

    - New style: make_key_schedule(cfg_dict)
    - Legacy:    make_key_schedule(kind, cfg_dict)  (kind overrides cfg_dict["kind"])
    """
    if cfg is None:
        if not isinstance(kind_or_cfg, dict):
            raise TypeError("make_key_schedule expects a dict, or (kind, dict)")
        return _make_key_schedule_from_dict(kind_or_cfg)

    kind = str(kind_or_cfg)
    cfg2 = dict(cfg)
    cfg2["kind"] = kind
    return _make_key_schedule_from_dict(cfg2)


def make_permutation(kind_or_cfg, cfg: Optional[Dict[str, Any]] = None) -> PermutationSchedule:
    """
    Backward compatible factory.

    - New style: make_permutation(cfg_dict)
    - Legacy:    make_permutation(kind, cfg_dict)
    """
    if cfg is None:
        if not isinstance(kind_or_cfg, dict):
            raise TypeError("make_permutation expects a dict, or (kind, dict)")
        return _make_permutation_from_dict(kind_or_cfg)

    kind = str(kind_or_cfg)
    cfg2 = dict(cfg)
    cfg2["kind"] = kind
    return _make_permutation_from_dict(cfg2)
