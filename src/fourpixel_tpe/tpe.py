
"""
fourpixel_tpe.tpe

Block-wise Thumbnail-Preserving Encryption (TPE) with:
- Sum-Preserving Encryption (SPE) inside blocks (3px / 4px)
- Chaotic (or PRNG) permutation inside blocks

This file is the "glue" between SPE core and keystream/permutation schedules.

Key design points for the Major Revision narrative:
- logistic is kept as a baseline chaos (1D).
- MCML (multi-coupled map lattice) is provided as a stronger chaos upgrade.
- Comparisons can be made fairly by using the same pipeline and only swapping
  (key_schedule_kind, perm_kind).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Any, Tuple, Optional
import copy
import numpy as np

from .spe_core import (
    spe_encrypt_3px_block,
    spe_decrypt_3px_block,
    spe_encrypt_4px_block,
    spe_decrypt_4px_block,
)
from .keystream import make_key_schedule, make_permutation
from .io_utils import cipher_preview_u8


@dataclass
class TPEConfig:
    # SPE mode: "3px" or "4px"
    spe_mode: str = "4px"
    # block size (b): each b×b block preserves sum (thumbnail pixel)
    block_size: int = 16

    # Key schedule kind: "logistic"|"cml"|"mcml"|"chacha20"
    key_schedule_kind: str = "logistic"
    # Key schedule parameters (dict). Must include at least:
    #  - master_key_hex
    #  - image_id
    #  - mode: "fixed"|"continuous"|"per_block"
    key_schedule_cfg: Dict[str, Any] = field(default_factory=dict)

    # Permutation kind: "logistic"|"cml"|"mcml"|"ijcml"|"chacha20"
    perm_kind: str = "logistic"
    # Permutation parameters (dict). Must include at least:
    #  - master_key_hex
    #  - image_id
    #  - seed_mode: "fixed"|"continuous"|"per_block"
    perm_cfg: Dict[str, Any] = field(default_factory=dict)

    # Channel seed strategy:
    #  - "shared":   same chaotic seeds across RGB channels (legacy baseline)
    #  - "per_channel": append channel tag to image_id for independent streams
    channel_mode: str = "per_channel"


def _ensure_block_multiple(img: np.ndarray, block_size: int) -> np.ndarray:
    """Compatibility helper (now non-strict).

    In the original paper implementation (see ``1140918_astronaut.py``), block
    processing uses ceil-based tiling and naturally supports images whose
    height/width are **not** divisible by ``block_size`` (the border blocks are
    simply smaller).

    Some refactors in this repository introduced a strict divisibility check in
    order to use a reshape-based block view. That strict check is the direct
    reason you encountered:

        ValueError: Image size (411x389) must be divisible by block_size=8

    To match the paper and improve robustness for arbitrary inputs, we keep this
    function for API compatibility but make it a no-op. Border blocks are handled
    by slicing in ``encrypt_image``/``decrypt_image`` and in
    ``thumbnail_from_blocks``.
    """
    return img

def _permute_flat(block_flat: np.ndarray, perm: np.ndarray) -> np.ndarray:
    return block_flat[perm]


def _invpermute_flat(block_flat: np.ndarray, inv_perm: np.ndarray) -> np.ndarray:
    return block_flat[inv_perm]


def encrypt_image(img_u8: np.ndarray, cfg: TPEConfig) -> np.ndarray:
    """Encrypt an image using block-wise permutation + SPE.
    
    Logic restored to match 1140918_astronaut.py:
    Output = SPE(Permutation(Input)).
    The output block remains permuted (spatial scrambling).
    """
    if img_u8.dtype != np.uint8:
        raise TypeError(f"encrypt_image expects uint8 image, got {img_u8.dtype}")

    spe_mode = cfg.spe_mode.lower().strip()
    if spe_mode not in ("3px", "4px"):
        raise ValueError(f"Unknown spe_mode: {cfg.spe_mode}")

    is_rgb = (img_u8.ndim == 3 and img_u8.shape[2] == 3)
    channels = 3 if is_rgb else 1
    H, W = img_u8.shape[:2]
    b = int(cfg.block_size)

    out = np.empty_like(img_u8, dtype=np.uint8 if spe_mode == "3px" else np.int16)

    def _cfg_for_channel(ch: int) -> TPEConfig:
        if channels == 1:
            return cfg
        if cfg.channel_mode == "per_channel":
            base_id = cfg.key_schedule_cfg.get("image_id", "img")
            c_key_cfg = {**cfg.key_schedule_cfg, "image_id": f"{base_id}|ch={ch}"}
            base_perm_id = cfg.perm_cfg.get("image_id", base_id)
            c_perm_cfg = {**cfg.perm_cfg, "image_id": f"{base_perm_id}|ch={ch}"}
            return TPEConfig(
                spe_mode=cfg.spe_mode,
                block_size=cfg.block_size,
                key_schedule_kind=cfg.key_schedule_kind,
                key_schedule_cfg=c_key_cfg,
                perm_kind=cfg.perm_kind,
                perm_cfg=c_perm_cfg,
                channel_mode=cfg.channel_mode,
            )
        return cfg

    for ch in range(channels):
        c_cfg = _cfg_for_channel(ch)
        key_schedule = make_key_schedule(c_cfg.key_schedule_kind, c_cfg.key_schedule_cfg)
        perm = make_permutation(c_cfg.perm_kind, c_cfg.perm_cfg)

        n_blocks_h = (H + b - 1) // b
        n_blocks_w = (W + b - 1) // b
        total_blocks = n_blocks_h * n_blocks_w
        block_keys = key_schedule.generate(total_blocks)

        block_idx = 0
        for by in range(n_blocks_h):
            y0 = by * b
            y1 = min(y0 + b, H)
            for bx in range(n_blocks_w):
                x0 = bx * b
                x1 = min(x0 + b, W)

                if is_rgb:
                    block = img_u8[y0:y1, x0:x1, ch]
                else:
                    block = img_u8[y0:y1, x0:x1]

                # 4px SPE requires treating input as standard uint8 initially
                # but we'll cast during SPE call
                
                block_flat = block.reshape(-1)
                k = int(block_keys[block_idx])

                p, _ = perm.indices(block_flat.size, block_idx, k)
                
                # 1. Permute
                permuted = block_flat[p]

                # 2. Encrypt
                if spe_mode == "3px":
                    enc_perm = spe_encrypt_3px_block(permuted.astype(np.uint8, copy=False), k)
                else:
                    # Input to SPE 4px is uint8, output is int16
                    enc_perm = spe_encrypt_4px_block(
                        permuted.astype(np.uint8, copy=False),
                        k,
                        block_index=block_idx,
                    )

                # 3. Store (NO Inverse Permutation here! Keep it scrambled)
                enc_block = enc_perm.reshape(block.shape)

                if is_rgb:
                    out[y0:y1, x0:x1, ch] = enc_block
                else:
                    out[y0:y1, x0:x1] = enc_block

                block_idx += 1

    return out


def decrypt_image(cipher: np.ndarray, cfg: TPEConfig) -> np.ndarray:
    """Decrypt an image produced by :func:`encrypt_image`.
    
    Logic restored to match 1140918_astronaut.py:
    Output = InversePermutation(InverseSPE(Input)).
    """
    spe_mode = cfg.spe_mode.lower().strip()
    if spe_mode == "3px":
        if cipher.dtype != np.uint8:
            raise TypeError(f"decrypt_image(3px) expects uint8 cipher, got {cipher.dtype}")
    elif spe_mode == "4px":
        if cipher.dtype != np.int16:
            raise TypeError(f"decrypt_image(4px) expects int16 cipher, got {cipher.dtype}")
    else:
        raise ValueError(f"Unknown spe_mode: {cfg.spe_mode}")

    is_rgb = (cipher.ndim == 3 and cipher.shape[2] == 3)
    channels = 3 if is_rgb else 1
    H, W = cipher.shape[:2]
    b = int(cfg.block_size)

    out = np.empty((H, W, 3), dtype=np.uint8) if is_rgb else np.empty((H, W), dtype=np.uint8)

    def _cfg_for_channel(ch: int) -> TPEConfig:
        if channels == 1:
            return cfg
        if cfg.channel_mode == "per_channel":
            base_id = cfg.key_schedule_cfg.get("image_id", "img")
            c_key_cfg = {**cfg.key_schedule_cfg, "image_id": f"{base_id}|ch={ch}"}
            base_perm_id = cfg.perm_cfg.get("image_id", base_id)
            c_perm_cfg = {**cfg.perm_cfg, "image_id": f"{base_perm_id}|ch={ch}"}
            return TPEConfig(
                spe_mode=cfg.spe_mode,
                block_size=cfg.block_size,
                key_schedule_kind=cfg.key_schedule_kind,
                key_schedule_cfg=c_key_cfg,
                perm_kind=cfg.perm_kind,
                perm_cfg=c_perm_cfg,
                channel_mode=cfg.channel_mode,
            )
        return cfg

    for ch in range(channels):
        c_cfg = _cfg_for_channel(ch)
        key_schedule = make_key_schedule(c_cfg.key_schedule_kind, c_cfg.key_schedule_cfg)
        perm = make_permutation(c_cfg.perm_kind, c_cfg.perm_cfg)

        n_blocks_h = (H + b - 1) // b
        n_blocks_w = (W + b - 1) // b
        total_blocks = n_blocks_h * n_blocks_w
        block_keys = key_schedule.generate(total_blocks)

        block_idx = 0
        for by in range(n_blocks_h):
            y0 = by * b
            y1 = min(y0 + b, H)
            for bx in range(n_blocks_w):
                x0 = bx * b
                x1 = min(x0 + b, W)

                if is_rgb:
                    block = cipher[y0:y1, x0:x1, ch]
                else:
                    block = cipher[y0:y1, x0:x1]

                block_flat = block.reshape(-1)
                k = int(block_keys[block_idx])

                _, inv_p = perm.indices(block_flat.size, block_idx, k)
                
                # 1. Decrypt (Input is already permuted)
                if spe_mode == "3px":
                    dec_perm = spe_decrypt_3px_block(block_flat.astype(np.uint8, copy=False), k)
                else:
                    dec_perm = spe_decrypt_4px_block(
                        block_flat.astype(np.int16, copy=False),
                        k,
                        block_index=block_idx,
                    )

                # 2. Inverse Permute
                dec_flat = dec_perm[inv_p]
                
                # 3. Store
                dec_block = dec_flat.reshape(block.shape)

                if is_rgb:
                    out[y0:y1, x0:x1, ch] = dec_block
                else:
                    out[y0:y1, x0:x1] = dec_block

                block_idx += 1

    return out


def thumbnail_from_blocks(img: np.ndarray, block_size: int) -> np.ndarray:
    b = int(block_size)

    if img.ndim == 2:
        img_f = img.astype(np.float32, copy=False)
        H, W = img_f.shape
        nbh = (H + b - 1) // b
        nbw = (W + b - 1) // b
        thumb = np.empty((nbh, nbw), dtype=np.float32)
        for by in range(nbh):
            y0 = by * b
            y1 = min(y0 + b, H)
            for bx in range(nbw):
                x0 = bx * b
                x1 = min(x0 + b, W)
                thumb[by, bx] = float(img_f[y0:y1, x0:x1].mean())
        return thumb

    if img.ndim == 3 and img.shape[2] == 3:
        img_f = img.astype(np.float32, copy=False)
        H, W, C = img_f.shape
        nbh = (H + b - 1) // b
        nbw = (W + b - 1) // b
        thumb = np.empty((nbh, nbw, C), dtype=np.float32)
        for by in range(nbh):
            y0 = by * b
            y1 = min(y0 + b, H)
            for bx in range(nbw):
                x0 = bx * b
                x1 = min(x0 + b, W)
                thumb[by, bx, :] = img_f[y0:y1, x0:x1, :].mean(axis=(0, 1))
        return thumb

    raise ValueError("thumbnail_from_blocks expects HxW or HxWx3 array")


def cipher_thumbnail_preview_u8(cipher: np.ndarray, cfg: TPEConfig) -> np.ndarray:
    return cipher_preview_u8(cipher, spe_mode=cfg.spe_mode)


def encrypt_image_with_preview(img_u8: np.ndarray, cfg: TPEConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Encrypt and also return a uint8 preview version of the ciphertext.

    Why this helper exists
    ----------------------
    In **4px** mode, the raw ciphertext is stored as a signed 16-bit array
    (`int16`). Some ciphertext elements can be <0 or >255 by construction
    (see `spe_core.encrypt_block_4pixel`). Any conversion of a 4px ciphertext
    into an 8-bit image (for display, JPEG, PNG, etc.) is therefore **lossy**.

    This helper returns both:
    - `cipher_raw`: the raw ciphertext (uint8 for 3px, int16 for 4px). This is
      the array you **must** feed into `decrypt_image` if you want lossless
      recovery.
    - `cipher_preview_u8`: a uint8 visualization-only image derived from
      `cipher_raw`. Never feed this preview back into `decrypt_image`.

    Notes
    -----
    - This function does *not* change any existing API: it is an additive
      convenience wrapper to help avoid accidentally overwriting `cipher_raw`
      with its preview.
    """

    cipher_raw = encrypt_image(img_u8, cfg)
    cipher_preview = cipher_preview_u8(cipher_raw, spe_mode=cfg.spe_mode)
    return cipher_raw, cipher_preview


def roundtrip_is_lossless(img_u8: np.ndarray, cfg: TPEConfig) -> bool:
    """Return True iff decrypt(encrypt(img)) is exactly equal to img.

    This is the precise condition that yields **PSNR = +inf** (MSE=0) for
    the original vs decrypted images. It is provided as a single-call sanity
    check for experiments and paper figures.
    """

    cipher = encrypt_image(img_u8, cfg)
    dec = decrypt_image(cipher, cfg)
    return np.array_equal(img_u8, dec)
