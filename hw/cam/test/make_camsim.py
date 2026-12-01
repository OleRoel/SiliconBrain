#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Simulated camera training data: MNIST images through the camera model.

Every image is shifted by up to +-4 pixels and scaled 0.7 .. 1.3 (as on the iPad bench), rendered
like a card (make_cards.render) and run through the camera pipeline model (make_cards.
camera_pixels: auto levels, background threshold, scaling to 20 pixels, centring). The result
is what the network would get from a perfect camera, in MNIST CSV format (label,p0..p783).
Compare with real recordings (cam_record.py) to see what the optics add.

Usage (from the repository root):
    uv run --project pytorch python hw/cam/test/make_camsim.py [--csv data/mnist_train.csv]
        [--n 60000] [--seed 11] [--threshold 64] [--out build/cam_data/camsim_train.csv]
"""

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "pytorch" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_cards import GRID, camera_pixels, render  # noqa: E402
from mnist_mlp.data import load_csv  # noqa: E402


def one(job):
    ink, dx, dy, s, thr = job
    v, _, _ = camera_pixels(render(ink.reshape(GRID, GRID) / 255.0, dx, dy, s), True, thr, True)
    return v.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", type=Path, default=ROOT / "data/mnist_train.csv")
    ap.add_argument("--n", type=int, default=0, help="images (default: all, in order)")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--threshold", type=int, default=64)
    ap.add_argument("--out", type=Path, default=ROOT / "build/cam_data/camsim_train.csv")
    args = ap.parse_args()

    labels, pixels = load_csv(args.csv)
    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(labels)) if not args.n else rng.choice(len(labels), args.n, replace=False)
    dx = np.round(rng.uniform(-4, 4, len(idx)), 1)
    dy = np.round(rng.uniform(-4, 4, len(idx)), 1)
    sc = np.round(rng.uniform(0.7, 1.3, len(idx)), 2)
    t = time.time()
    with Pool() as pool:
        out = pool.map(one, [(pixels[i], dx[k], dy[k], sc[k], args.threshold) for k, i in enumerate(idx)],
                       chunksize=256)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = np.column_stack([labels[idx], np.array(out)]).astype(np.int64)
    np.savetxt(args.out, rows, fmt="%d", delimiter=",")
    print(f"{len(idx)} images in {time.time() - t:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
