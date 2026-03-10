"""Plot thumbnail-SSIM style curves directly from existing images.

Use case
--------
You already have:
  - original image (plaintext)
  - several decrypted images (or any images you want to compare)

This script computes:
  1) Full-resolution exact match / PSNR / SSIM
  2) Block-average thumbnail SSIM as a function of block_size (like thumbnail_thumb_ssim.png)

Example (Windows / PowerShell):
  python plot_thumb_ssim_from_images.py \
    --orig images/cat_only.png \
    --comp out/3px_logistic_dec_cat_only.png=3px_logistic \
    --comp out/3px_mcml_dec_cat_only.png=3px_mcml \
    --comp out/4px_logistic_dec_cat_only.png=4px_logistic \
    --comp out/4px_mcml_dec_cat_only.png=4px_mcml \
    --block-sizes 8 16 32 64 \
    --out thumb_ssim_from_existing.png

Notes
-----
- If the decrypted images are perfectly identical to the original, you should see:
    exact_match=True, PSNR=inf, SSIM=1.0
  and the thumbnail-SSIM curves will be exactly 1.0 for all block sizes.

Dependencies: pillow, numpy, matplotlib, scikit-image
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as structural_similarity


def _annotate_line_ends(
    ax: plt.Axes,
    lines: List[plt.Line2D],
    labels: List[str],
    *,
    x_pad_frac: float = 0.03,
    x_text_offset_pts: float = 6.0,
    y_step_pts: float = 10.0,
    fmt: str = "{label}",
    fontsize: int = 9,
) -> None:
    """Write a label next to the right-end of each line.

    Why this is needed
    ------------------
    When all curves have identical (x, y) samples (e.g., all SSIM==1.0), the plotted
    lines overlap perfectly, and only the last-drawn line is visible. Line-end labels
    make it explicit that multiple algorithms produce identical curves.

    Implementation notes
    --------------------
    - The label text itself is vertically offset in *display points* (not data units)
      so we do not change any plotted data.
    - We expand the x-axis limits to make room for the labels.
    """

    if len(lines) != len(labels):
        raise ValueError("lines and labels must have the same length")
    if not lines:
        return

    # Expand x-limits to make room for text
    x0, x1 = ax.get_xlim()
    xspan = (x1 - x0) if (x1 - x0) != 0 else 1.0
    ax.set_xlim(x0, x1 + xspan * x_pad_frac)

    n = len(lines)
    # Center the offsets around 0 so the label stack is balanced.
    # Example for n=4 and y_step_pts=10: [-15, -5, +5, +15]
    offsets = [(i - (n - 1) / 2.0) * y_step_pts for i in range(n)]

    for line, label, dy in zip(lines, labels, offsets):
        xdata = line.get_xdata()
        ydata = line.get_ydata()
        if len(xdata) == 0:
            continue

        x_end = float(xdata[-1])
        y_end = float(ydata[-1])

        text = fmt.format(label=label, y=y_end, x=x_end)

        ax.annotate(
            text,
            xy=(x_end, y_end),
            xytext=(x_text_offset_pts, dy),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=fontsize,
            color=line.get_color(),
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.65),
        )


def load_u8_rgb(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return arr


def mse_u8(a: np.ndarray, b: np.ndarray) -> float:
    a16 = a.astype(np.int16)
    b16 = b.astype(np.int16)
    diff = a16 - b16
    return float(np.mean(diff * diff))


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = mse_u8(a, b)
    if mse == 0.0:
        return float("inf")
    return 10.0 * float(np.log10((255.0 * 255.0) / mse))


def ssim_u8(a: np.ndarray, b: np.ndarray) -> float:
    if a.ndim == 2:
        return float(structural_similarity(a, b, data_range=255))
    # RGB: average channel SSIM
    s = []
    for c in range(a.shape[-1]):
        s.append(structural_similarity(a[..., c], b[..., c], data_range=255))
    return float(np.mean(s))


def thumbnail_from_blocks(img: np.ndarray, block: int) -> np.ndarray:
    """Block-average thumbnail (same idea as tpe.thumbnail_from_blocks).

    Returns a uint8 image where each block is filled with the rounded mean of that block.
    """
    if block <= 0:
        raise ValueError("block must be positive")

    h, w = img.shape[:2]
    hh = (h // block) * block
    ww = (w // block) * block

    if hh == 0 or ww == 0:
        raise ValueError(f"block={block} too large for image {h}x{w}")

    img_crop = img[:hh, :ww]

    out = np.empty_like(img_crop, dtype=np.uint8)

    if img_crop.ndim == 2:
        for y in range(0, hh, block):
            for x in range(0, ww, block):
                m = float(np.mean(img_crop[y : y + block, x : x + block], dtype=np.float64))
                v = int(np.clip(np.round(m), 0, 255))
                out[y : y + block, x : x + block] = v
        return out

    # RGB
    for y in range(0, hh, block):
        for x in range(0, ww, block):
            blk = img_crop[y : y + block, x : x + block, :].astype(np.float64)
            m = np.mean(blk, axis=(0, 1))  # (3,)
            v = np.clip(np.round(m), 0, 255).astype(np.uint8)
            out[y : y + block, x : x + block, :] = v

    return out


@dataclass
class CompItem:
    path: Path
    label: str


def parse_comp(item: str) -> CompItem:
    # format: path=label
    if "=" not in item:
        raise argparse.ArgumentTypeError("--comp must be like path=label")
    p, lbl = item.split("=", 1)
    p = Path(p)
    if not p.exists():
        raise argparse.ArgumentTypeError(f"file not found: {p}")
    lbl = lbl.strip()
    if not lbl:
        raise argparse.ArgumentTypeError("label cannot be empty")
    return CompItem(path=p, label=lbl)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", type=Path, required=True, help="Path to original (plaintext) image")
    ap.add_argument(
        "--comp",
        type=parse_comp,
        action="append",
        required=True,
        help="Comparison image as path=label (repeatable)",
    )
    ap.add_argument(
        "--block-sizes",
        type=int,
        nargs="+",
        default=[8, 16, 32, 64],
        help="Block sizes for thumbnail curves",
    )
    ap.add_argument("--out", type=Path, default=Path("thumb_ssim_from_existing.png"))
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-block thumbnail SSIM values with full precision.",
    )
    ap.add_argument(
        "--no-legend",
        action="store_true",
        help="Hide legend (useful when using on-line labels).",
    )
    ap.add_argument(
        "--label-lines",
        dest="label_lines",
        action="store_true",
        default=True,
        help="Write labels next to each curve endpoint (recommended when curves overlap).",
    )
    ap.add_argument(
        "--no-label-lines",
        dest="label_lines",
        action="store_false",
        help="Disable on-line labels.",
    )
    ap.add_argument(
        "--label-x-pad",
        type=float,
        default=0.08,
        help="Extra x-axis padding (fraction of x-span) to make room for on-line labels.",
    )
    ap.add_argument(
        "--label-y-step",
        type=float,
        default=10.0,
        help="Vertical separation between labels (in points) when curves overlap.",
    )
    ap.add_argument(
        "--label-fmt",
        type=str,
        default="{label}",
        help=(
            "Label text format. Available fields: {label}, {y}, {block}. "
            "Example: '{label} (SSIM={y:.6f})'"
        ),
    )

    args = ap.parse_args()

    orig = load_u8_rgb(args.orig)

    # Full-res metrics
    print(f"[orig] {args.orig} shape={orig.shape}")
    for item in args.comp:
        comp = load_u8_rgb(item.path)
        if comp.shape != orig.shape:
            raise SystemExit(f"Shape mismatch: {item.path} {comp.shape} vs orig {orig.shape}")
        exact = bool(np.array_equal(orig, comp))
        p = psnr_u8(orig, comp)
        s = ssim_u8(orig, comp)
        print(f"[{item.label}] exact_match={exact}  PSNR={p}  SSIM={s}")

    # Thumbnail curves
    blocks = args.block_sizes
    blocks_sorted = sorted(set(blocks))

    tp_cache = {b: thumbnail_from_blocks(orig, b) for b in blocks_sorted}

    curves = []
    for item in args.comp:
        comp = load_u8_rgb(item.path)
        ys = []
        for b in blocks_sorted:
            tc = thumbnail_from_blocks(comp, b)
            ys.append(ssim_u8(tp_cache[b], tc))
        curves.append((item.label, ys))

    if args.verbose:
        print("\n[thumb-ssim] per-block values (higher precision)")
        header = "block_size=" + ",".join(str(b) for b in blocks_sorted)
        print("  " + header)
        for label, ys in curves:
            vals = ",".join(f"{v:.12f}" for v in ys)
            print(f"  {label}: {vals}")

    # Plot
    fig, ax = plt.subplots()
    lines = []
    labels = []
    marker_cycle = ["o", "s", "^", "D", "P", "X", "v", "<", ">"]
    for i, (label, ys) in enumerate(curves):
        (ln,) = ax.plot(
            blocks_sorted,
            ys,
            marker=marker_cycle[i % len(marker_cycle)],
            linewidth=1.6,
            markersize=5,
            label=label,
        )
        lines.append(ln)
        labels.append(label)
    plt.title("Thumbnail SSIM (original vs comparison thumbnails)")
    plt.xlabel("block_size")
    plt.ylabel("SSIM")
    plt.grid(True)

    if args.label_lines:
        _annotate_line_ends(
            ax,
            lines,
            labels,
            x_pad_frac=float(args.label_x_pad),
            y_step_pts=float(args.label_y_step),
            fmt=str(args.label_fmt),
        )

    if not args.no_legend:
        ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"\n[saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
