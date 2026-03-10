
"""
fourpixel_tpe.io_utils

I/O helpers for reading/writing images and cipher arrays.

Fixes included in this revision:
- Path strings are stripped to avoid accidental leading spaces causing OSError.
- Pillow Image.fromarray(..., mode=...) deprecation avoided by letting Pillow infer mode.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Union, Tuple, Dict, Any, Optional
import numpy as np
from PIL import Image


PathLike = Union[str, Path]


def _norm_path(p: PathLike) -> Path:
    if isinstance(p, Path):
        return p
    return Path(str(p).strip())


def imread_u8(path: PathLike) -> np.ndarray:
    p = _norm_path(path)
    with Image.open(p) as im:
        # keep RGB for consistency (even if source is grayscale)
        im = im.convert("RGB")
        arr = np.array(im, dtype=np.uint8)
    return arr


def imwrite_u8(path: PathLike, img_u8: np.ndarray) -> None:
    p = _norm_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if img_u8.dtype != np.uint8:
        raise TypeError(f"imwrite_u8 expects uint8, got {img_u8.dtype}")
    # Let Pillow infer mode ("L" or "RGB") from array shape
    Image.fromarray(img_u8).save(p)


def save_cipher_npz(path: PathLike, cipher: np.ndarray, *, spe_mode: str, block_size: int, meta: Dict[str, Any] | None = None) -> None:
    p = _norm_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cipher": cipher,
        "spe_mode": np.array([spe_mode], dtype=object),
        "block_size": np.array([int(block_size)], dtype=np.int32),
    }
    if meta:
        # store as npz object arrays
        for k, v in meta.items():
            payload[f"meta_{k}"] = np.array([v], dtype=object)
    np.savez_compressed(p, **payload)


def load_cipher_npz(path: PathLike) -> Tuple[np.ndarray, str, int, Dict[str, Any]]:
    p = _norm_path(path)
    with np.load(p, allow_pickle=True) as data:
        cipher = data["cipher"]
        spe_mode = str(data["spe_mode"][0])
        block_size = int(data["block_size"][0])
        meta: Dict[str, Any] = {}
        for k in data.files:
            if k.startswith("meta_"):
                meta[k[len("meta_"):]] = data[k][0]
    return cipher, spe_mode, block_size, meta


def cipher_preview_u8(cipher: np.ndarray, *, spe_mode: Optional[str] = None) -> np.ndarray:
    """Return a uint8 visualization of a cipher image.

    Notes
    -----
    * Some pipelines store 4px ciphers as int16/uint16 buffers (e.g., robustness experiments).
      If we **clip** int16 values to [0,255], large regions may saturate and create misleading
      artifacts (e.g., vertical striping). For visualization we therefore default to a
      **byte-wrap** (mod 256) view when `spe_mode == "4px"`.
    * `spe_mode` is optional for backwards compatibility with older scripts that called
      `cipher_preview_u8(cipher)` without specifying the mode.
    """
    if spe_mode is None:
        # Heuristic: 4px pipelines often carry int16/uint16 buffers; 3px tends to stay in uint8.
        if cipher.dtype.kind in ("i", "u") and cipher.dtype.itemsize > 1:
            spe_mode = "4px"
        else:
            spe_mode = "3px"

    if spe_mode == "3px":
        if cipher.dtype == np.uint8:
            return cipher
        return np.clip(cipher, 0, 255).astype(np.uint8)

    # spe_mode == "4px" (or any other value treated as 4px-like)
    if cipher.dtype == np.uint8:
        return cipher
    if cipher.dtype.kind in ("i", "u"):
        # Wrap to bytes (mod 256) to avoid saturation artifacts in previews.
        return (cipher.astype(np.int64) & 0xFF).astype(np.uint8)

    # Fallback for float buffers (rare)
    return np.clip(cipher, 0, 255).astype(np.uint8)

def apply_center_crop_u8(img_u8: np.ndarray, frac: float) -> np.ndarray:
    """Center 'crop/occlusion' disturbance: zero-out a central rectangle.

    Parameters
    ----------
    frac : float
        Occlusion fraction relative to image size, e.g. 0.1 means mask ~10% of H and W.
    """
    img = np.asarray(img_u8)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    p = float(frac)
    if p <= 0:
        return img.copy()

    H, W = img.shape[:2]
    dh = max(1, int(round(H * p)))
    dw = max(1, int(round(W * p)))

    y0 = (H - dh) // 2
    x0 = (W - dw) // 2
    y1 = min(H, y0 + dh)
    x1 = min(W, x0 + dw)

    out = img.copy()
    if out.ndim == 2:
        out[y0:y1, x0:x1] = 0
    else:
        out[y0:y1, x0:x1, :] = 0
    return out


def jpeg_roundtrip_u8(img_u8: np.ndarray, quality: int = 90) -> np.ndarray:
    """Simulate JPEG compression + decompression (in-memory)."""
    img = np.asarray(img_u8)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    q = int(quality)
    q = max(1, min(95, q))  # PIL recommended range

    if img.ndim == 2:
        im = Image.fromarray(img, mode="L")
    elif img.ndim == 3 and img.shape[2] == 3:
        im = Image.fromarray(img, mode="RGB")
    else:
        raise ValueError(f"Unsupported image shape: {img.shape}")

    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=q, optimize=True)
    buf.seek(0)

    with Image.open(buf) as im2:
        if img.ndim == 2:
            im2 = im2.convert("L")
        else:
            im2 = im2.convert("RGB")
        out = np.array(im2, dtype=np.uint8)
    return out
