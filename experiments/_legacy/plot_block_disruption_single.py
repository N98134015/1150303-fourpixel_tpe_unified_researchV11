"""Single-image block disruption figure (paper-style).

This script reproduces the *layout* used by the original paper prototype
`1140918_astronaut.py` for the color block-disruption comparison:

  - Leftmost column: original color image
  - Top row: 3px encrypted previews for multiple block sizes
  - Bottom row: 4px encrypted previews for the same block sizes

Only *one* PNG is produced:

    Color_Block_Disruption_Comparsion_<image_id>.png

Note: the filename keeps the original paper's "Comparsion" spelling to
avoid breaking existing manuscript/figure references.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fourpixel_tpe.io_utils import cipher_preview_u8, imread_u8
from fourpixel_tpe.tpe import TPEConfig, encrypt_image


def _build_cfg(
    *,
    image_id: str,
    master_key_hex: str,
    spe_mode: str,
    block_size: int,
    key_kind: str,
    perm_kind: str,
    key_mode: str,
    perm_seed_mode: str,
    channel_mode: str,
    burn_in: int,
    lattice_size: int,
) -> TPEConfig:
    key_cfg = {
        "mode": key_mode,
        "master_key_hex": master_key_hex,
        "image_id": image_id,
        "burn_in": burn_in,
        "lattice_size": lattice_size,
        "twist": True,
    }
    perm_cfg = {
        "seed_mode": perm_seed_mode,
        "master_key_hex": master_key_hex,
        "image_id": image_id,
        "burn_in": burn_in,
        "lattice_size": lattice_size,
        "twist": True,
    }
    return TPEConfig(
        block_size=block_size,
        spe_mode=spe_mode,
        key_schedule_kind=key_kind,
        key_schedule_cfg=key_cfg,
        perm_kind=perm_kind,
        perm_cfg=perm_cfg,
        channel_mode=channel_mode,
    )


def _parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate paper-style color block disruption comparison figure (single image)."
    )
    p.add_argument("--input", required=True, help="Input image path (color preferred).")
    p.add_argument("--out-dir", default="./out", help="Directory to save the PNG figure.")

    p.add_argument(
        "--block-sizes",
        type=int,
        nargs="+",
        default=[8, 16, 32, 64],
        help="Block sizes to visualize (default: 8 16 32 64).",
    )
    p.add_argument(
        "--master-key-hex",
        required=True,
        help="Master key as hex string (e.g., 32 hex chars for 128-bit).",
    )
    p.add_argument("--burn-in", type=int, default=100, help="Chaos burn-in steps.")
    p.add_argument("--lattice-size", type=int, default=16, help="Lattice size (for CML/MCML; kept for API parity).")

    p.add_argument("--key-kind", default="logistic", help="Key schedule kind (default: logistic).")
    p.add_argument("--perm-kind", default="logistic", help="Permutation kind (default: logistic).")
    p.add_argument(
        "--key-mode",
        default="continuous",
        choices=["continuous", "block"],
        help="Key schedule mode (default: continuous).",
    )
    p.add_argument(
        "--perm-seed-mode",
        default="continuous",
        choices=["continuous", "fixed"],
        help="Permutation seed mode (default: continuous).",
    )
    p.add_argument(
        "--channel-mode",
        default="shared",
        choices=["shared", "independent"],
        help="Channel mode (default: shared).",
    )
    p.add_argument(
        "--image-id",
        default=None,
        help="Optional image_id override (defaults to input filename stem).",
    )
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    args = _parse_args(argv)

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(str(in_path))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_id = args.image_id or in_path.stem
    master_key_hex = args.master_key_hex

    # --- Load input as uint8 RGB ---
    img = imread_u8(str(in_path))
    if img.ndim == 2:
        # Promote grayscale to RGB for a consistent "Color" figure.
        img_color = np.stack([img, img, img], axis=-1)
    else:
        img_color = img

    block_sizes: List[int] = list(args.block_sizes)
    n = len(block_sizes)

    # --- Encrypt previews for each block size (3px & 4px) ---
    enc3_list: List[np.ndarray] = []
    enc4_list: List[np.ndarray] = []
    for b in block_sizes:
        cfg3 = _build_cfg(
            image_id=image_id,
            master_key_hex=master_key_hex,
            spe_mode="3px",
            block_size=b,
            key_kind=args.key_kind,
            perm_kind=args.perm_kind,
            key_mode=args.key_mode,
            perm_seed_mode=args.perm_seed_mode,
            channel_mode=args.channel_mode,
            burn_in=args.burn_in,
            lattice_size=args.lattice_size,
        )
        cfg4 = _build_cfg(
            image_id=image_id,
            master_key_hex=master_key_hex,
            spe_mode="4px",
            block_size=b,
            key_kind=args.key_kind,
            perm_kind=args.perm_kind,
            key_mode=args.key_mode,
            perm_seed_mode=args.perm_seed_mode,
            channel_mode=args.channel_mode,
            burn_in=args.burn_in,
            lattice_size=args.lattice_size,
        )

        c3 = encrypt_image(img_color, cfg3)
        c4 = encrypt_image(img_color, cfg4)

        enc3_list.append(cipher_preview_u8(c3, spe_mode="3px"))
        enc4_list.append(cipher_preview_u8(c4, spe_mode="4px"))

    # --- Plot (paper layout) ---
    fig, axes = plt.subplots(2, n + 1, figsize=(5 * (n + 1), 10))
    fig.suptitle(
        f"Color Block Disruption Comparison (Block Sizes: {block_sizes})",
        fontsize=16,
    )

    # Leftmost column: original (top), blank (bottom)
    axes[0, 0].imshow(img_color)
    axes[0, 0].set_title("Original Color")
    axes[0, 0].axis("off")
    axes[1, 0].axis("off")

    # Remaining columns: 3px row then 4px row
    for i, b in enumerate(block_sizes):
        ax3 = axes[0, i + 1]
        ax4 = axes[1, i + 1]

        ax3.imshow(enc3_list[i])
        ax3.set_title(f"Color Enc 3px\nBlock {b}x{b}")
        ax3.axis("off")

        ax4.imshow(enc4_list[i])
        ax4.set_title(f"Color Enc 4px\nBlock {b}x{b}")
        ax4.axis("off")

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    # Keep the paper's historical filename spelling: "Comparsion".
    out_path = out_dir / f"Color_Block_Disruption_Comparsion_{image_id}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"[OK] Saved: {out_path}")


if __name__ == "__main__":
    main()
