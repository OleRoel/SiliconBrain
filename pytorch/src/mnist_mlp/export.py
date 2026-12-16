# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""mnist-export: write a trained MLP (.pt) as a self-contained ONNX file and
check it with onnx.checker and onnxruntime.

    uv run mnist-export out/mnist_mlp.pt     # -> out/mnist_mlp.onnx
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from mnist_mlp.data import DATA_DIR, load_csv, scale_pixels
from mnist_mlp.model import MLP, load

# Stored in the ONNX metadata so the importer can check the input convention.
INPUT_SCALING = "x = pixel / 252.45 + 0.01 (pixel 0..255, row-major 28x28)"


def strip_node_metadata(proto) -> None:
    """Drops the per-node metadata and doc strings the dynamo exporter writes (stack traces
    with local file paths). They do not affect the network or its fixfold hash."""
    for node in proto.graph.node:
        del node.metadata_props[:]
        node.doc_string = ""


def export_onnx(model, path: Path, check_x: np.ndarray) -> None:
    model.eval()
    example = torch.zeros(1, model.sizes[0])
    program = torch.onnx.export(
        model,
        (example,),
        dynamo=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}},
        external_data=False,
    )
    program.save(str(path), external_data=False)

    proto = onnx.load(str(path))
    strip_node_metadata(proto)
    meta = [("input_scaling", INPUT_SCALING), ("sizes", ",".join(map(str, model.sizes)))]
    if hasattr(model, "arch"):
        meta.append(("arch", model.arch))
    for key, value in meta:
        entry = proto.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.checker.check_model(proto, full_check=True)
    onnx.save(proto, str(path))

    ops = [n.op_type for n in proto.graph.node]
    opset = max(o.version for o in proto.opset_import if o.domain in ("", "ai.onnx"))
    print(f"Wrote {path} (opset {opset}, {path.stat().st_size} bytes): {' -> '.join(ops)}")

    # onnxruntime must agree with PyTorch
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = check_x.astype(np.float32)
    got = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    with torch.no_grad():
        want = model(torch.from_numpy(x)).numpy()
    diff = float(np.abs(got - want).max())
    same = bool((got.argmax(1) == want.argmax(1)).all())
    print(f"onnxruntime vs. PyTorch on {len(x)} samples: max |diff| {diff:.2e}, argmax {'equal' if same else 'DIFFERS'}")
    if diff > 1e-4 or not same:
        raise SystemExit("ONNX export check failed")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="model saved by mnist-train (.pt)")
    p.add_argument("--out", type=Path, help="ONNX file (default: checkpoint with .onnx)")
    p.add_argument("--test", type=Path, default=DATA_DIR / "mnist_test.csv")
    args = p.parse_args()
    _, pixels = load_csv(args.test)
    export_onnx(load(args.checkpoint), args.out or args.checkpoint.with_suffix(".onnx"), scale_pixels(pixels[:256]))


if __name__ == "__main__":
    main()
