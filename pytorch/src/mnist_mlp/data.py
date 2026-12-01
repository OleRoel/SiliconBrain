# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""MNIST from the project's raw CSV files (data/Makefile: `make dl_mnist`).

Rows are `label,p0..p783` with pixels 0..255. Pixels are scaled exactly like
nn/train/NN/Data.hs and the camera feeder ROM (hw/cam/rtl/cam_nn_feeder.vhd):

    x = p / 252.45 + 0.01

A network trained with any other input scaling would still pass the CSV tests
but get wrong inputs from the camera.
"""

from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / "pytorch" / "out" / "cache"


def scale_pixels(pixels: np.ndarray) -> np.ndarray:
    """Raw 0..255 pixels -> network inputs (float64, as in the Haskell code)."""
    return pixels.astype(np.float64) / 252.45 + 0.01


def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels int64 [N], raw pixels uint8 [N, 784]); cached as .npz."""
    path = Path(path)
    cache = CACHE_DIR / (path.stem + ".npz")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        with np.load(cache) as z:
            return z["labels"], z["pixels"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (run 'make dl_mnist' in {DATA_DIR})")
    rows = np.loadtxt(path, delimiter=",", dtype=np.uint8)
    if rows.ndim != 2 or rows.shape[1] != 785:
        raise ValueError(f"{path}: expected 785 columns, got shape {rows.shape}")
    labels = rows[:, 0].astype(np.int64)
    pixels = np.ascontiguousarray(rows[:, 1:])
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, labels=labels, pixels=pixels)
    return labels, pixels
