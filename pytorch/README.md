# pytorch – MNIST MLP training and ONNX export

Trains the 784-64-10 ReLU MLP that `nn_core` runs, in PyTorch instead of `nn-train`, and
exports it to ONNX as the input for a Haskell ONNX importer (ONNX → `[QLayer]` →
`NN.CodeGen` → Clash). Project managed with [uv](https://docs.astral.sh/uv/) (Python 3.13,
CPU-only PyTorch wheels).

```sh
cd pytorch
uv sync                                  # create .venv from uv.lock
uv run mnist-train                       # train, check Q8.8, write out/mnist_mlp.{pt,onnx}
uv run mnist-train --act leaky3 --out out/mnist_leaky3   # LeakyReLU, slope 1/8 (2^-k only)
uv run mnist-export out/mnist_mlp.pt     # re-export an existing checkpoint
uv run mnist-qnet2onnx ../nn/generated/network.qnet out/qnet.onnx   # quantized net -> ONNX
```

Import into the Haskell flow from the repository root with `make onnx` (→ `build/onnx/`);
`make onnx-test` runs the importer checks (`nn/tests/onnx_import.sh`, using
`tests/onnx_variants.py` to write the same network with other operator patterns).

Needs `data/mnist_train.csv` and `data/mnist_test.csv` (`make dl_mnist` in `data/`); the
parsed arrays are cached in `out/cache/`. `out/` is git-ignored.

**Conventions the hardware relies on:**

- Input scaling `x = pixel / 252.45 + 0.01`, as `nn/train/NN/Data.hs` and the camera feeder
  ROM. Other scaling still passes the CSV tests but breaks the camera path. The ONNX file
  carries this in its metadata (`input_scaling`).
- Hidden layers ReLU or LeakyReLU with slope 2⁻ᵏ (`--act leaky<k>`; the core shifts negative
  values right, so other slopes are rejected by the importer), output linear (logits, no
  softmax); the hardware takes the first maximum.
- `mnist-train` also reports the accuracy with the exact fixed-point arithmetic of
  `NN.Fixed.goldenForward` (copy in `src/mnist_mlp/fixed.py`), Q format chosen like
  `nn-train`.

The ONNX graph is exported with the dynamo exporter, weights inline (no `.data` file),
dynamic batch dimension, and checked against PyTorch with onnxruntime.
