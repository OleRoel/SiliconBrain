# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""mnist-qnet2onnx: write a quantized network.qnet (nn-train) as ONNX.

The weights are the exact fixed-point values (raw / 2^frac, exact in float32),
so `nn-train onnx --frac <frac>` on the result must reproduce the same
network.qnet, hash and golden.txt. Used by nn/tests/onnx_import.sh.

    uv run mnist-qnet2onnx ../nn/generated/network.qnet out/qnet.onnx
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from mnist_mlp.data import DATA_DIR, load_csv, scale_pixels
from mnist_mlp.export import export_onnx
from mnist_mlp.model import MLP


def read_qnet(path: Path):
    """-> (frac, [(w int [out, in], b int [out], act)])"""
    rows = [line.split() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    frac = next(int(r[1]) for r in rows if r[0] == "frac")
    layers, i = [], 0
    while i < len(rows):
        if rows[i][0] != "layer":
            i += 1
            continue
        n_in, n_out, act = int(rows[i][1]), int(rows[i][2]), rows[i][3]
        w = np.array([[int(v) for v in r] for r in rows[i + 1 : i + 1 + n_out]], dtype=np.int64)
        b = np.array([int(v) for v in rows[i + 1 + n_out]], dtype=np.int64)
        if w.shape != (n_out, n_in) or b.shape != (n_out,):
            raise ValueError(f"{path}: layer {len(layers) + 1} has the wrong shape")
        layers.append((w, b, act))
        i += n_out + 2
    return frac, layers


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("qnet", type=Path)
    p.add_argument("onnx", type=Path)
    p.add_argument("--test", type=Path, default=DATA_DIR / "mnist_test.csv")
    args = p.parse_args()

    frac, layers = read_qnet(args.qnet)
    acts = [act for _, _, act in layers]
    hidden = acts[0] if len(acts) > 1 else "relu"
    if acts != [hidden] * (len(layers) - 1) + ["none"]:
        raise SystemExit(f"{args.qnet}: expected one activation on all hidden layers and a linear output, got {acts}")
    sizes = [layers[0][0].shape[1]] + [w.shape[0] for w, _, _ in layers]
    model = MLP(sizes, hidden)
    with torch.no_grad():
        for lin, (w, b, _) in zip(model.linear_layers(), layers):
            lin.weight.copy_(torch.from_numpy(w / 2.0**frac))
            lin.bias.copy_(torch.from_numpy(b / 2.0**frac))
    _, pixels = load_csv(args.test)
    args.onnx.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(model, args.onnx, scale_pixels(pixels[:256]))


if __name__ == "__main__":
    main()
