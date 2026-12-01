"""Training data utilities.

The runtime package deliberately keeps training-only dependencies out of the
import path.  Modules in this package must stay importable with the core
dependencies (stdlib + Pillow), so data preparation can be tested without a
GPU stack.
"""

from .iu_xray import (
    IuXraySample,
    build_samples,
    download_images,
    load_metadata,
    split_samples,
    write_dataset,
)

__all__ = [
    "IuXraySample",
    "build_samples",
    "download_images",
    "load_metadata",
    "split_samples",
    "write_dataset",
]
