# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Write the same MLP as several ONNX graphs, to test the Haskell importer.

    uv run python tests/onnx_variants.py out/mnist_mlp.onnx out/variants

Takes the weights of an exported Gemm -> Relu -> Gemm model and rebuilds it
with other operator patterns that must import to the identical network
(ok_*.onnx), plus graphs the importer must reject (bad_*.onnx). Every ok_*
graph is checked against the original with onnxruntime. The bad_conv_* /
bad_pool_* graphs are small CNNs with Conv / MaxPool settings fixfold does
not support (uneven Conv padding, stride, groups, a convolution on a flat
vector, MaxPool padding). Even Conv padding (pads [p,p,p,p]) is supported
by fixfold.
"""

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from mnist_mlp.data import DATA_DIR, load_csv, scale_pixels

OPSET = 17
IR_VERSION = 9  # onnxruntime 1.31 reads up to IR 13; onnx 1.23 would write 14


def model(name, nodes, inits, in_shape, out="logits", check=True):
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, in_shape)],
        [helper.make_tensor_value_info(out, TensorProto.FLOAT, ["batch", 10])],
        [numpy_helper.from_array(v, k) for k, v in inits.items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=IR_VERSION, producer_name="onnx_variants")
    if check:  # bad_no_flatten is invalid ONNX on purpose
        onnx.checker.check_model(m, full_check=True)
    return m


def cnn(name, conv=None, pool=None, flat_input=False, chans=4):
    """Reshape -> Conv 3x3 -> Relu -> MaxPool 2 -> Flatten -> Gemm 10, with
    extra Conv / MaxPool attributes; valid ONNX (checked)."""
    conv, pool = dict(conv or {}), dict(pool or {})
    rng = np.random.default_rng(1)
    groups = conv.get("group", 1)
    c_in = groups  # one input channel per group
    pads = conv.get("pads", [0] * 4)  # [top, left, bottom, right]; rows and columns padded alike here
    stride = conv.get("strides", [1, 1])[0]
    side = 28
    conv_side = (side + pads[0] + pads[2] - 3) // stride + 1
    k, ps = pool.get("kernel_shape", [2, 2])[0], pool.get("strides", [2, 2])[0]
    ppads = pool.get("pads", [0] * 4)
    pool_side = (conv_side + ppads[0] + ppads[2] - k) // ps + 1
    n = chans * pool_side * pool_side
    pool.setdefault("kernel_shape", [2, 2])
    pool.setdefault("strides", [2, 2])
    f32 = np.float32
    inits = {"shape": np.array([-1, c_in, 28, 28], np.int64),
             "cw": rng.normal(size=(chans, c_in // groups, 3, 3)).astype(f32), "cb": np.zeros(chans, f32),
             "dw": rng.normal(size=(10, n)).astype(f32), "db": np.zeros(10, f32)}
    nodes = [helper.make_node("Reshape", ["x", "shape"], ["img"])] if not flat_input else []
    nodes += [
        helper.make_node("Conv", ["x" if flat_input else "img", "cw", "cb"], ["c"], kernel_shape=[3, 3], **conv),
        helper.make_node("Relu", ["c"], ["r"]),
        helper.make_node("MaxPool", ["r"], ["p"], **pool),
        helper.make_node("Flatten", ["p"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "dw", "db"], ["logits"], transB=1),
    ]
    if flat_input:  # Conv on [batch, 784]: invalid ONNX on purpose
        del inits["shape"]
        return model(name, nodes, inits, ["batch", 784], check=False)
    return model(name, nodes, inits, ["batch", 784 * c_in])


def const(name, value):
    return helper.make_node("Constant", [], [name], value=numpy_helper.from_array(value, name + "_t"))


def main() -> None:
    src, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    g = onnx.load(str(src)).graph
    t = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    gemms = [n for n in g.node if n.op_type == "Gemm"]
    w1, b1 = t[gemms[0].input[1]], t[gemms[0].input[2]]  # [64, 784], [64]
    w2, b2 = t[gemms[1].input[1]], t[gemms[1].input[2]]  # [10, 64], [10]
    f32 = np.float32
    flat = ["batch", 784]
    img = ["batch", 1, 28, 28]

    variants = {
        # MatMul with input-major weights, separate Add; bias as [1, 10]
        "ok_matmul_add": model("matmul_add", [
            helper.make_node("MatMul", ["x", "w1t"], ["h"]),
            helper.make_node("Add", ["h", "b1"], ["hb"]),
            helper.make_node("Relu", ["hb"], ["r"]),
            helper.make_node("MatMul", ["r", "w2t"], ["o"]),
            helper.make_node("Add", ["b2", "o"], ["logits"]),  # constant first
        ], {"w1t": w1.T.copy(), "b1": b1, "w2t": w2.T.copy(), "b2": b2.reshape(1, 10)}, flat),
        # image input, Flatten, Gemm transB = 0, Dropout, weights as Constant node, Softmax
        "ok_flatten_softmax": model("flatten_softmax", [
            helper.make_node("Flatten", ["x"], ["f"], axis=1),
            helper.make_node("Gemm", ["f", "w1t", "b1"], ["h"], transB=0),
            helper.make_node("Relu", ["h"], ["r"]),
            helper.make_node("Dropout", ["r"], ["d"]),
            const("w2", w2),
            helper.make_node("Gemm", ["d", "w2", "b2"], ["o"], transB=1),
            helper.make_node("Softmax", ["o"], ["logits"], axis=1),
        ], {"w1t": w1.T.copy(), "b1": b1, "b2": b2}, img),
        # Reshape + Identity, alpha/beta scaling (powers of two: exact)
        "ok_reshape_alpha": model("reshape_alpha", [
            helper.make_node("Reshape", ["x", "shape"], ["f"]),
            helper.make_node("Identity", ["f"], ["i"]),
            helper.make_node("Gemm", ["i", "w1h", "b1"], ["h"], transB=1, alpha=2.0),
            helper.make_node("Relu", ["h"], ["r"]),
            helper.make_node("Gemm", ["r", "w2", "b2d"], ["logits"], transB=1, beta=0.5),
        ], {"shape": np.array([-1, 784], np.int64), "w1h": (w1 / f32(2)).astype(f32), "b1": b1,
            "w2": w2, "b2d": (b2 * f32(2)).astype(f32)}, img),
        # must be rejected: unsupported activation (Sigmoid / Tanh: fixfold only, since 2026-11-24)
        "bad_elu": model("elu", [
            helper.make_node("Gemm", ["x", "w1", "b1"], ["h"], transB=1),
            helper.make_node("Elu", ["h"], ["r"]),
            helper.make_node("Gemm", ["r", "w2", "b2"], ["logits"], transB=1),
        ], {"w1": w1, "b1": b1, "w2": w2, "b2": b2}, flat),
        # must be rejected: LeakyRelu slope that is not 2^-k (PyTorch default 0.01)
        "bad_leaky_alpha": model("leaky_alpha", [
            helper.make_node("Gemm", ["x", "w1", "b1"], ["h"], transB=1),
            helper.make_node("LeakyRelu", ["h"], ["r"], alpha=0.01),
            helper.make_node("Gemm", ["r", "w2", "b2"], ["logits"], transB=1),
        ], {"w1": w1, "b1": b1, "w2": w2, "b2": b2}, flat),
        # must be rejected: dense layer on the image without Flatten
        "bad_no_flatten": model("no_flatten", [
            helper.make_node("Gemm", ["x", "w1", "b1"], ["h"], transB=1),
            helper.make_node("Relu", ["h"], ["r"]),
            helper.make_node("Gemm", ["r", "w2", "b2"], ["logits"], transB=1),
        ], {"w1": w1, "b1": b1, "w2": w2, "b2": b2}, img, check=False),
    }
    # must be rejected by fixfold (Conv / MaxPool settings it does not build)
    variants["bad_conv_pad"] = cnn("conv_pad", conv={"pads": [1, 1, 0, 0]})  # top / left only
    variants["bad_conv_stride"] = cnn("conv_stride", conv={"strides": [2, 2]})
    variants["bad_conv_group"] = cnn("conv_group", conv={"group": 2}, chans=4)
    variants["bad_conv_flat"] = cnn("conv_flat", flat_input=True)
    variants["bad_pool_stride"] = cnn("pool_stride", pool={"strides": [1, 1]})
    variants["bad_pool_pad"] = cnn("pool_pad", pool={"pads": [1, 1, 1, 1]})
    # must be rejected: weights are a graph input, not a constant
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["x", "w1", "b1"], ["h"], transB=1),
         helper.make_node("Relu", ["h"], ["r"]),
         helper.make_node("Gemm", ["r", "w2", "b2"], ["logits"], transB=1)],
        "weight_input",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, flat),
         helper.make_tensor_value_info("w1", TensorProto.FLOAT, [64, 784])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 10])],
        [numpy_helper.from_array(v, k) for k, v in {"b1": b1, "w2": w2, "b2": b2}.items()],
    )
    variants["bad_weight_input"] = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=IR_VERSION)

    _, pixels = load_csv(DATA_DIR / "mnist_test.csv")
    x = scale_pixels(pixels[:256]).astype(np.float32)
    ref = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    want = ref.run(None, {ref.get_inputs()[0].name: x})[0].argmax(1)
    for name, m in variants.items():
        path = out_dir / f"{name}.onnx"
        onnx.save(m, str(path))
        if name.startswith("ok_"):
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            shape = [d.dim_value or -1 for d in m.graph.input[0].type.tensor_type.shape.dim]
            got = sess.run(None, {"x": x.reshape([len(x)] + shape[1:])})[0].argmax(1)
            if not (got == want).all():
                raise SystemExit(f"{name}: onnxruntime argmax differs from {src}")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
