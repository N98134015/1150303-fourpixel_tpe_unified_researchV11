# -*- coding: utf-8 -*-
"""experiments/plot_all_figures.py

Unified entry-point to generate ALL paper figures without tracking multiple scripts.

This is a thin dispatcher that forwards arguments to the legacy plot scripts that
were moved under experiments/_legacy/ to reduce clutter.

Usage
-----
# (1) Security figures (histogram / correlation / DCT / etc.)
python experiments/plot_all_figures.py security --input images/astronaut.png --out-dir out/fig_security \
  --master-key-hex <hex> --methods "TPE-3px-b8-mcml/ijcml" ...

# (2) Paper-style composite figures
python experiments/plot_all_figures.py paper --input images/astronaut.png --out-dir out/fig_paper \
  --master-key-hex <hex> --spe-modes 3px 4px --block-sizes 8 16 32 64 ...

# (3) Robustness curves from CSV results
python experiments/plot_all_figures.py robustness --in-dir out/grid_astronaut --out-dir out/fig_robust

# (4) Paper-style single-image *block disruption* comparison (Original, Enc 3px, Enc 4px)
python experiments/plot_all_figures.py disruption --input images/rocket.png --out-dir out/fig_paper \
  --master-key-hex <hex> --block-sizes 8 16 32 64 --burn-in 100 --lattice-size 16

Notes
-----
- All arguments after the subcommand are forwarded as-is to the underlying legacy script.
- You can still run the legacy scripts directly under experiments/_legacy/ if you want.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _ensure_paths() -> None:
    # Allow running from repo root without installing as a package
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def main() -> None:
    _ensure_paths()

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd",
        choices=["security", "paper", "robustness", "disruption"],
        help="which figure set to generate",
    )
    # Forward everything else verbatim to the underlying legacy script.
    # NOTE: Using a plain positional (instead of subparsers) allows users to pass
    # options like `--input ...` without needing an extra `--` separator.
    ap.add_argument("args", nargs=argparse.REMAINDER)
    ns = ap.parse_args()

    if ns.cmd == "security":
        from experiments._legacy import plot_security_figures as mod
        argv0 = "plot_security_figures.py"
    elif ns.cmd == "paper":
        from experiments._legacy import plot_paper_style_figures as mod
        argv0 = "plot_paper_style_figures.py"
    elif ns.cmd == "robustness":
        from experiments._legacy import plot_robustness_curves as mod
        argv0 = "plot_robustness_curves.py"
    elif ns.cmd == "disruption":
        from experiments._legacy import plot_block_disruption_single as mod
        argv0 = "plot_block_disruption_single.py"
    else:
        raise SystemExit(f"Unknown cmd: {ns.cmd}")

    old_argv = sys.argv[:]
    try:
        sys.argv = [argv0] + list(ns.args)
        mod.main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
