#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Ein Suchnetz mit DCT-parametrisierter zweiter Faltung (train_search.py --dct1 K) als ONNX in der
zerlegten Form fuer fixfold (train_search.Separable, wie out/dct/scripts/export_separable.py fuer
das MNIST-CNN): conv0 -> depthwise 3x3 mit den Basismustern (0 / +-1, ohne Multiplizierer) ->
1x1-Faltung mit den Koeffizienten -> dense. Geprueft: die zerlegte Form gegen das Netz aus dem
Training (float).

    cd SiliconBrain/pytorch && uv run python search/scripts/export_dct_sep.py search/runs/realdct8.pt OUT.onnx
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from train_search import load_model, separable               # noqa: E402
from mnist_mlp.data import DATA_DIR, load_csv, scale_pixels  # noqa: E402
from mnist_mlp.export import export_onnx                     # noqa: E402


def main():
    src, _cfg = load_model(sys.argv[1])
    assert src.dct1 > 0, "kein DCT-Netz (dct1 = 0)"
    m = separable(src)
    print(f"Basis P (je {src.dct1} Muster):\n{m.net[4].weight[:src.dct1, 0].detach().numpy().astype(int)}")

    _, p = load_csv(DATA_DIR / "mnist_test.csv")
    x = torch.from_numpy(scale_pixels(p[:2000])).float()
    with torch.no_grad():
        a, b = m(x), src(x)
        d = (a - b).abs().max().item()
        same = (a.argmax(1) == b.argmax(1)).float().mean().item()
    print(f"zerlegt gegen Training (float, 2000 Bilder): max |diff| {d:.2e}, argmax gleich {100 * same:.2f} %")
    export_onnx(m, Path(sys.argv[2]), scale_pixels(p[:256]))


if __name__ == "__main__":
    main()
