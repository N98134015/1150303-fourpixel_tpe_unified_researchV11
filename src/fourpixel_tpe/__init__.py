"""fourpixel_tpe

Four-Pixel Thumbnail-Preserving Encryption (TPE) research codebase.

This package is designed for *reproducible experiments* and paper-oriented
evaluation, rather than production deployment.

Main entry points
-----------------
- :class:`fourpixel_tpe.tpe.TPEConfig`
- :func:`fourpixel_tpe.tpe.encrypt_image`
- :func:`fourpixel_tpe.tpe.decrypt_image`
- CLI: ``python -m fourpixel_tpe.cli --help``

Project versioning
------------------
This repo is generated as an integration artifact (V2). For research traceability,
the version is fixed here; you may update it as you iterate.
"""

from __future__ import annotations

__all__ = [
    "__version__",
    "TPEConfig",
    "encrypt_image",
    "decrypt_image",
    "thumbnail_from_blocks",
]

__version__ = "0.2.0"

from .tpe import TPEConfig, encrypt_image, decrypt_image, thumbnail_from_blocks
