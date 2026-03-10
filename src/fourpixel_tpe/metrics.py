"""fourpixel_tpe.metrics

集中管理論文常用的影像密碼評估指標：
- Entropy
- Pixel correlation (H/V/D)
- NPCR / UACI
- PSNR
- SSIM

實作原則
- 盡量以 uint8 為輸入（cipher preview 也可用 uint8）
- Color 影像：依通道計算後平均（或回傳每通道結果）

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Tuple, Optional

import numpy as np
from scipy.stats import pearsonr, chi2
from skimage.metrics import structural_similarity as ssim

# Optional dependency: used only to compute *finite* log p-values for extreme
# chi-square statistics where SciPy may return logsf=-inf due to floating underflow.
try:  # pragma: no cover
    import mpmath as _mp
except Exception:  # pragma: no cover
    _mp = None


def shannon_entropy_u8(img: np.ndarray) -> float:
    """Shannon entropy (bits) for uint8 image.

    If RGB, computes entropy per channel and returns the mean.
    """
    if img.dtype != np.uint8:
        raise TypeError(f"entropy expects uint8, got {img.dtype}")

    if img.ndim == 2:
        hist = np.bincount(img.reshape(-1), minlength=256).astype(np.float64)
        p = hist / hist.sum()
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())

    if img.ndim == 3 and img.shape[2] == 3:
        ent = [shannon_entropy_u8(img[..., ch]) for ch in range(3)]
        return float(np.mean(ent))

    raise ValueError(f"Unsupported image shape: {img.shape}")


def histogram_chi_square_u8(img: np.ndarray) -> Tuple[float, float]:
    """Histogram Chi-square test against uniform distribution.

    Returns (chi_square, p_value).

    Notes
    -----
    - 256 bins, degrees of freedom = 255.
    - 對 RGB：先取每像素 3 通道平均得到灰階，再計算（與 1140702.ipynb 的做法一致）。
    """
    if img.dtype != np.uint8:
        raise TypeError("histogram_chi_square expects uint8")

    if img.ndim == 3 and img.shape[2] == 3:
        img = np.round(img.mean(axis=2)).astype(np.uint8)
    if img.ndim != 2:
        raise ValueError(f"Unsupported image shape: {img.shape}")

    counts = np.bincount(img.reshape(-1), minlength=256).astype(np.float64)
    total = counts.sum()
    if total == 0:
        return 0.0, 1.0

    expected = total / 256.0
    chi_square = float(((counts - expected) ** 2 / expected).sum())
    df = 255
    p_value = float(1.0 - chi2.cdf(chi_square, df))
    return chi_square, p_value


def _to_gray_u8(img_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 image to 2D grayscale uint8 via per-pixel channel mean.

    This matches the convention already used in :func:`histogram_chi_square_u8`:
    for RGB, compute ``round(mean(R,G,B))`` per pixel.
    """
    if img_u8.dtype != np.uint8:
        raise TypeError("_to_gray_u8 expects uint8")

    if img_u8.ndim == 2:
        return img_u8
    if img_u8.ndim == 3 and img_u8.shape[2] == 3:
        return np.round(img_u8.mean(axis=2)).astype(np.uint8)
    raise ValueError(f"Unsupported image shape: {img_u8.shape}")


def _uniform_chi_square_from_counts(counts: np.ndarray) -> Tuple[float, float, int, float]:
    """Compute Pearson χ² statistic against 256-bin uniform expectation.

    Parameters
    ----------
    counts:
        1D array length 256 (counts per bin).

    Returns
    -------
    chi_square : float
    p_value_legacy : float
        Computed as ``1 - chi2.cdf(chi_square, df)`` to preserve legacy behavior.
    df : int
        Degrees of freedom (=255).
    n : float
        Total count.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 1 or counts.size != 256:
        raise ValueError("counts must be a length-256 vector")
    n = float(counts.sum())
    if n <= 0:
        return 0.0, 1.0, 255, 0.0

    expected = n / 256.0
    chi_square = float(((counts - expected) ** 2 / expected).sum())
    df = 255
    # Legacy computation (may underflow to 0 for extreme chi_square)
    p_value_legacy = float(1.0 - chi2.cdf(chi_square, df))
    return chi_square, p_value_legacy, df, n


def chi_square_gof_extras(
    chi_square: float,
    *,
    df: int = 255,
    n: Optional[float] = None,
    prefix: str = "hist_chi",
) -> Dict[str, float]:
    """Add numerically-stable GOF diagnostics for an existing χ² statistic.

    This helper is designed for *backwards compatibility*:
    - keep the original columns (e.g., ``hist_chi_square`` and ``hist_chi_pvalue``)
    - add readable diagnostics (log p-value and reduced χ²)

    Output keys
    -----------
    {prefix}_df
    {prefix}_n
    {prefix}_reduced
    {prefix}_ln_p
    {prefix}_log10_p
    {prefix}_neglog10_p

    Notes
    -----
    ``chi2.logsf`` is used instead of ``1 - chi2.cdf`` to avoid p-value underflow.
    """
    df_i = int(df)
    chi = float(chi_square)

    # Stable log survival function: ln(p)
    #
    # NOTE: For extreme tails (very large chi-square), SciPy may still return
    # logsf=-inf due to floating underflow. In that case we optionally fall
    # back to mpmath's regularized incomplete gamma (high-precision) to produce
    # a finite log p-value.
    ln_p = float(chi2.logsf(chi, df_i))
    if (not np.isfinite(ln_p)) and (_mp is not None):  # pragma: no cover
        old_dps = _mp.mp.dps
        try:
            # Moderate precision is enough for stable log-values.
            _mp.mp.dps = max(50, old_dps)
            a = _mp.mpf(df_i) / 2
            z = _mp.mpf(chi) / 2
            # Q(a,z) = gammainc(a, z, inf) / gamma(a)
            q = _mp.gammainc(a, z, _mp.inf) / _mp.gamma(a)
            if q > 0:
                ln_p = float(_mp.log(q))
        finally:
            _mp.mp.dps = old_dps

    # Convert to log10(p)
    log10_p = float(ln_p / np.log(10.0)) if np.isfinite(ln_p) else float("-inf")
    neglog10_p = float(-log10_p) if np.isfinite(log10_p) else float("inf")
    reduced = float(chi / df_i) if df_i > 0 else float("nan")

    out: Dict[str, float] = {
        f"{prefix}_df": float(df_i),
        f"{prefix}_reduced": reduced,
        f"{prefix}_ln_p": ln_p,
        f"{prefix}_log10_p": log10_p,
        f"{prefix}_neglog10_p": neglog10_p,
    }
    if n is not None:
        out[f"{prefix}_n"] = float(n)
    return out


def histogram_chi_square_u8_detail(img: np.ndarray, *, prefix: str = "hist_chi") -> Dict[str, float]:
    """Uniform (256-bin) χ² GOF diagnostics on a uint8 cipher preview.

    This function does **not** replace :func:`histogram_chi_square_u8`.
    It is intended to *augment* the legacy outputs with:
    - reduced χ² (= χ² / df)
    - log-scale p-value (base-10 and natural log)

    The underlying test is still:
      - grayscale via RGB mean
      - 256 bins
      - uniform expectation
      - df = 255
    """
    if img.dtype != np.uint8:
        raise TypeError("histogram_chi_square_u8_detail expects uint8")

    gray = _to_gray_u8(img)
    counts = np.bincount(gray.reshape(-1), minlength=256)
    chi, _p_legacy, df, n = _uniform_chi_square_from_counts(counts)
    return chi_square_gof_extras(chi, df=df, n=n, prefix=prefix)


def histogram_chi_square_bytes(cipher: np.ndarray) -> Tuple[float, float, int, float]:
    """Uniform (256-bin) χ² GOF over the **raw byte stream** of a cipher array.

    Definition
    ----------
    - Flatten the cipher array as bytes (two's complement for signed ints)
    - Compute a 256-bin histogram over byte values [0..255]
    - Test against uniform expectation

    This is different from :func:`histogram_chi_square_u8`, which tests the
    *cipher preview* image after possible mode-dependent projection (e.g., 4px
    preview may wrap int16 to low 8 bits).
    """
    arr = np.ascontiguousarray(cipher)
    byte_view = arr.view(np.uint8).reshape(-1)
    counts = np.bincount(byte_view, minlength=256)
    chi, p_legacy, df, n = _uniform_chi_square_from_counts(counts)
    return chi, p_legacy, df, n


def histogram_chi_square_bytes_detail(cipher: np.ndarray, *, prefix: str = "hist_byte") -> Dict[str, float]:
    """Stable log-p and reduced χ² for :func:`histogram_chi_square_bytes`."""
    chi, _p_legacy, df, n = histogram_chi_square_bytes(cipher)
    return chi_square_gof_extras(chi, df=df, n=n, prefix=prefix)


def plain_cipher_hist_distance_u8(
    plain_u8: np.ndarray,
    cipher_preview_u8: np.ndarray,
    *,
    prefix: str = "plain_cipher",
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Histogram *distance* between plaintext and ciphertext preview (uint8).

    Motivation
    ----------
    The legacy χ² GOF answers: "Does the ciphertext histogram look uniform?"
    A separate (and often more directly relevant) question is: "How different is
    the ciphertext histogram from the plaintext histogram?"  This function
    provides **distribution distances** (not p-values).

    Definition (Oi / Ei)
    --------------------
    Let O_i be the plaintext 256-bin histogram (after RGB->gray mean).
    Let E_i be the ciphertext preview 256-bin histogram (same preprocessing).
    We normalize both histograms to probabilities p_i, q_i for scale invariance.

    Returned metrics
    ----------------
    {prefix}_chi2_dist :
        Symmetric χ² distance (computer-vision form)
        0.5 * Σ ( (p_i - q_i)^2 / (p_i + q_i + eps) ).
    {prefix}_tv :
        Total variation distance 0.5 * Σ |p_i - q_i|.
    {prefix}_js_div :
        Jensen–Shannon divergence (base-2, in bits).

    Notes
    -----
    - These distances are **not** GOF p-values.
    - Using grayscale mean matches the existing GOF convention for consistency.
    """
    if plain_u8.dtype != np.uint8 or cipher_preview_u8.dtype != np.uint8:
        raise TypeError("plain_cipher_hist_distance_u8 expects uint8 inputs")

    p_gray = _to_gray_u8(plain_u8)
    c_gray = _to_gray_u8(cipher_preview_u8)

    p_counts = np.bincount(p_gray.reshape(-1), minlength=256).astype(np.float64)
    c_counts = np.bincount(c_gray.reshape(-1), minlength=256).astype(np.float64)

    p_sum = float(p_counts.sum())
    c_sum = float(c_counts.sum())
    if p_sum <= 0 or c_sum <= 0:
        return {
            f"{prefix}_chi2_dist": 0.0,
            f"{prefix}_tv": 0.0,
            f"{prefix}_js_div": 0.0,
        }

    p = p_counts / p_sum
    q = c_counts / c_sum

    chi2_dist = float(0.5 * np.sum(((p - q) ** 2) / (p + q + float(eps))))
    tv = float(0.5 * np.sum(np.abs(p - q)))

    m = 0.5 * (p + q)
    # JS divergence in bits; mask zeros to avoid 0*log(0)
    p_mask = p > 0
    q_mask = q > 0
    js = 0.5 * float(np.sum(p[p_mask] * np.log2((p[p_mask] + eps) / (m[p_mask] + eps))))
    js += 0.5 * float(np.sum(q[q_mask] * np.log2((q[q_mask] + eps) / (m[q_mask] + eps))))

    return {
        f"{prefix}_chi2_dist": chi2_dist,
        f"{prefix}_tv": tv,
        f"{prefix}_js_div": js,
    }


def _sample_pairs(img_u8: np.ndarray, direction: Literal["H", "V", "D"], n: int, rng: np.random.Generator):
    if img_u8.ndim != 2:
        raise ValueError("_sample_pairs expects 2D array")
    h, w = img_u8.shape

    if direction == "H":
        # (x,y) vs (x,y+1)
        xs = rng.integers(0, h, size=n)
        ys = rng.integers(0, w - 1, size=n)
        a = img_u8[xs, ys]
        b = img_u8[xs, ys + 1]
        return a, b

    if direction == "V":
        xs = rng.integers(0, h - 1, size=n)
        ys = rng.integers(0, w, size=n)
        a = img_u8[xs, ys]
        b = img_u8[xs + 1, ys]
        return a, b

    if direction == "D":
        xs = rng.integers(0, h - 1, size=n)
        ys = rng.integers(0, w - 1, size=n)
        a = img_u8[xs, ys]
        b = img_u8[xs + 1, ys + 1]
        return a, b

    raise ValueError(f"Unknown direction: {direction}")


def pixel_correlation_u8(img: np.ndarray, *, n_samples: int = 5000, seed: int = 0) -> Dict[str, float]:
    """Pixel correlation (Pearson) for H/V/D.

    Returns dict with keys: H, V, D.
    For RGB: returns averaged correlation across channels.
    """
    if img.dtype != np.uint8:
        raise TypeError(f"pixel_correlation expects uint8, got {img.dtype}")

    rng = np.random.default_rng(seed)

    def corr2d(ch_img: np.ndarray) -> Dict[str, float]:
        out = {}
        for d in ("H", "V", "D"):
            a, b = _sample_pairs(ch_img, d, n_samples, rng)
            # pearsonr returns (corr, pvalue)
            out[d] = float(pearsonr(a.astype(np.float64), b.astype(np.float64))[0])
        return out

    if img.ndim == 2:
        return corr2d(img)

    if img.ndim == 3 and img.shape[2] == 3:
        all_corr = [corr2d(img[..., ch]) for ch in range(3)]
        return {
            "H": float(np.mean([c["H"] for c in all_corr])),
            "V": float(np.mean([c["V"] for c in all_corr])),
            "D": float(np.mean([c["D"] for c in all_corr])),
        }

    raise ValueError(f"Unsupported image shape: {img.shape}")


def npcr_uaci_u8(img1: np.ndarray, img2: np.ndarray) -> Tuple[float, float]:
    """Compute NPCR(%) and UACI(%) between two uint8 images (same shape)."""
    if img1.shape != img2.shape:
        raise ValueError("Images must have the same shape")
    if img1.dtype != np.uint8 or img2.dtype != np.uint8:
        raise TypeError("npcr_uaci expects uint8 images")

    if img1.ndim == 2:
        diff = img1 != img2
        npcr = float(diff.mean() * 100)
        uaci = float((np.abs(img1.astype(np.float64) - img2.astype(np.float64)) / 255.0).mean() * 100)
        return npcr, uaci

    if img1.ndim == 3 and img1.shape[2] == 3:
        diff_map = np.any(img1 != img2, axis=2)
        npcr = float(diff_map.mean() * 100)
        absdiff = np.abs(img1.astype(np.float64) - img2.astype(np.float64))
        # channel-averaged UACI
        uaci = float((absdiff.sum(axis=2) / (255.0 * 3)).mean() * 100)
        return npcr, uaci

    raise ValueError(f"Unsupported image shape: {img1.shape}")


def psnr_u8(img1: np.ndarray, img2: np.ndarray) -> float:
    """PSNR in dB for uint8 images."""
    if img1.shape != img2.shape:
        raise ValueError("Images must have the same shape")
    if img1.dtype != np.uint8 or img2.dtype != np.uint8:
        raise TypeError("psnr expects uint8")

    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10((255.0 ** 2) / mse))

def _auto_win_size(h: int, w: int, preferred: int = 7) -> int | None:
    m = min(h, w)
    # SSIM 至少要 3x3 才合理（2x2 在 skimage 會出問題）
    if m < 3:
        return None
    ws = min(preferred, m)
    if ws % 2 == 0:
        ws -= 1
    if ws < 3:
        return None
    return ws

def ssim_u8(img1: np.ndarray, img2: np.ndarray) -> float:
    """SSIM wrapper that is robust to small images.

    `skimage.metrics.structural_similarity` defaults to `win_size=7`, which raises a
    ValueError when either image dimension is < 7. In our pipeline this can happen
    for very small thumbnails.

    We therefore choose `win_size = min(7, min(H,W))`, adjusted to be odd.
    """
    img1 = np.asarray(img1)
    img2 = np.asarray(img2)
    if img1.shape != img2.shape:
        raise ValueError(f"ssim_u8: shape mismatch {img1.shape} vs {img2.shape}")

    h, w = img1.shape[0], img1.shape[1]
    m = int(min(h, w))
    if m < 3:
        raise ValueError(
            f"ssim_u8: image too small for SSIM (H,W)=({h},{w}). "
            "Need at least 3x3."
        )

    win = 7 if m >= 7 else m
    if win % 2 == 0:
        win -= 1
    if win < 3:
        win = 3  # should not happen due to m<3 guard

    if img1.ndim == 2:
        return float(ssim(img1, img2, data_range=255, win_size=win))
    return float(ssim(img1, img2, data_range=255, win_size=win, channel_axis=-1))


@dataclass
class MetricReport:
    entropy: float
    correlation_H: float
    correlation_V: float
    correlation_D: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "Entropy": float(self.entropy),
            "Corr_H": float(self.correlation_H),
            "Corr_V": float(self.correlation_V),
            "Corr_D": float(self.correlation_D),
        }

def basic_security_metrics(cipher_u8: np.ndarray, *, corr_samples: int = 5000, seed: int = 0) -> MetricReport:
    ent = shannon_entropy_u8(cipher_u8)
    corr = pixel_correlation_u8(cipher_u8, n_samples=corr_samples, seed=seed)
    return MetricReport(entropy=ent, correlation_H=corr["H"], correlation_V=corr["V"], correlation_D=corr["D"])

def mse_u8(a: np.ndarray, b: np.ndarray) -> float:
    """Mean Squared Error for uint8-like images."""
    a_f = a.astype(np.float32)
    b_f = b.astype(np.float32)
    return float(np.mean((a_f - b_f) ** 2))

# ----------------------------
# Extended metrics for V2 research pipeline
# ----------------------------

def npcr_uaci_u8_region(img1: np.ndarray, img2: np.ndarray, *, y0: int, y1: int, x0: int, x1: int) -> Tuple[float, float]:
    """NPCR/UACI on a spatial region [y0:y1, x0:x1].

    This is a convenience wrapper to compute *local* diffusion metrics
    (e.g., within the block that contains a perturbed plaintext pixel).

    Parameters
    ----------
    img1, img2 : np.ndarray
        uint8 images with the same shape.
    y0, y1, x0, x1 : int
        Region bounds (will be clipped to image size).

    Returns
    -------
    (npcr_percent, uaci_percent)
    """
    if img1.shape != img2.shape:
        raise ValueError("Images must have the same shape")
    if img1.dtype != np.uint8 or img2.dtype != np.uint8:
        raise TypeError("npcr_uaci_u8_region expects uint8 images")

    H, W = img1.shape[:2]
    y0c, y1c = max(0, int(y0)), min(H, int(y1))
    x0c, x1c = max(0, int(x0)), min(W, int(x1))
    if y1c <= y0c or x1c <= x0c:
        # empty region
        return 0.0, 0.0

    return npcr_uaci_u8(img1[y0c:y1c, x0c:x1c, ...], img2[y0c:y1c, x0c:x1c, ...])


def block_bounds_for_pixel(H: int, W: int, block_size: int, y: int, x: int) -> Tuple[int, int, int, int]:
    """Return (y0,y1,x0,x1) bounds for the block containing (y,x) under ceil-tiling.

    This matches the block partitioning used in :func:`fourpixel_tpe.tpe.encrypt_image`
    and :func:`fourpixel_tpe.tpe.decrypt_image` (ceil-based, border blocks allowed).

    Notes
    -----
    - This uses integer division by block_size, then clamps at borders.
    - If y/x is outside image, it is clipped into valid range.
    """
    b = max(int(block_size), 1)
    y = int(np.clip(y, 0, H - 1))
    x = int(np.clip(x, 0, W - 1))
    by = y // b
    bx = x // b
    y0 = by * b
    x0 = bx * b
    y1 = min(y0 + b, H)
    x1 = min(x0 + b, W)
    return y0, y1, x0, x1


def diffusion_metrics_global_local_diff(
    cipher1_u8: np.ndarray,
    cipher2_u8: np.ndarray,
    *,
    block_size: int,
    perturbed_y: int,
    perturbed_x: int,
) -> Dict[str, float]:
    """Compute global/local NPCR+UACI and their differences.

    Definitions (as used in our rebuttal-oriented pipeline):
      - global: NPCR/UACI over the entire ciphertext preview
      - local:  NPCR/UACI restricted to the block containing the perturbed pixel
      - diff:   global - local

    This is designed to quantify the *cross-block diffusion* improvement when switching
    from per-block to continuous permutation/key scheduling.
    """
    g_npcr, g_uaci = npcr_uaci_u8(cipher1_u8, cipher2_u8)
    H, W = cipher1_u8.shape[:2]
    y0, y1, x0, x1 = block_bounds_for_pixel(H, W, block_size, perturbed_y, perturbed_x)
    l_npcr, l_uaci = npcr_uaci_u8_region(cipher1_u8, cipher2_u8, y0=y0, y1=y1, x0=x0, x1=x1)
    return {
        "npcr_global": float(g_npcr),
        "uaci_global": float(g_uaci),
        "npcr_local": float(l_npcr),
        "uaci_local": float(l_uaci),
        "npcr_diff": float(g_npcr - l_npcr),
        "uaci_diff": float(g_uaci - l_uaci),
        "local_y0": int(y0),
        "local_y1": int(y1),
        "local_x0": int(x0),
        "local_x1": int(x1),
    }


def disrupt_metrics_u8(plain_u8: np.ndarray, cipher_preview_u8: np.ndarray) -> Dict[str, float]:
    """Perceptual disruption metrics between plaintext and ciphertext preview.

    Returns:
      - disrupt_psnr: PSNR(plain, cipher_preview)
      - disrupt_ssim: SSIM(plain, cipher_preview)

    Notes
    -----
    For 4px mode, ciphertext preview is typically obtained by clipping int16 cipher to uint8.
    Therefore these disruption metrics characterize the *visible preview* level of protection
    (not the raw int16 cipher distribution).
    """
    return {
        "disrupt_psnr": float(psnr_u8(plain_u8, cipher_preview_u8)),
        "disrupt_ssim": float(ssim_u8(plain_u8, cipher_preview_u8)),
    }


def block_sum_mse(
    plain_u8: np.ndarray,
    cipher: np.ndarray,
    *,
    block_size: int,
) -> Dict[str, float]:
    """Check block-sum preservation (mean-square error of per-block sums).

    This metric is useful for *sanity checking* the TPE property:

      sum(plain block) == sum(cipher block)

    For RGB images, this is computed per-channel and then averaged.

    Parameters
    ----------
    plain_u8 : np.ndarray
        uint8 image.
    cipher : np.ndarray
        Cipher image; may be uint8 (3px) or int16 (4px). Any integer dtype is accepted.

    Returns
    -------
    dict with keys:
      - blocksum_mse
      - blocksum_mae
      - blocksum_max_abs
      - n_blocks
    """
    if plain_u8.dtype != np.uint8:
        raise TypeError("plain_u8 must be uint8")
    if plain_u8.shape[:2] != cipher.shape[:2]:
        raise ValueError("plain and cipher must share H,W")

    b = max(int(block_size), 1)
    H, W = plain_u8.shape[:2]
    is_rgb = (plain_u8.ndim == 3 and plain_u8.shape[2] == 3)
    C = 3 if is_rgb else 1

    # Convert cipher to int64 for safe summation
    cipher_i = cipher.astype(np.int64, copy=False)
    plain_i = plain_u8.astype(np.int64, copy=False)

    nbh = (H + b - 1) // b
    nbw = (W + b - 1) // b
    diffs = []
    for by in range(nbh):
        y0 = by * b
        y1 = min(y0 + b, H)
        for bx in range(nbw):
            x0 = bx * b
            x1 = min(x0 + b, W)
            if is_rgb:
                sp = plain_i[y0:y1, x0:x1, :].sum(axis=(0, 1))
                sc = cipher_i[y0:y1, x0:x1, :].sum(axis=(0, 1))
                d = (sc - sp).astype(np.float64)
                diffs.append(float(np.mean(d)))
            else:
                sp = plain_i[y0:y1, x0:x1].sum()
                sc = cipher_i[y0:y1, x0:x1].sum()
                diffs.append(float(sc - sp))

    diffs = np.asarray(diffs, dtype=np.float64)
    return {
        "blocksum_mse": float(np.mean(diffs ** 2)),
        "blocksum_mae": float(np.mean(np.abs(diffs))),
        "blocksum_max_abs": float(np.max(np.abs(diffs)) if diffs.size else 0.0),
        "n_blocks": int(diffs.size),
    }