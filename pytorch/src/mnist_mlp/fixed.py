# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Fixed-point check, a NumPy copy of nn/train/NN/Fixed.hs.

Only for reporting what the network will score on the FPGA; the Haskell
importer does the real quantization and code generation.

    acc    = (bias << f) + sum_i x[i] * w[o][i]
    result = saturate16 (acc >> f)       (arithmetic shift = floor)
    result = activation result           ("none", "relu", "leaky<k>": x < 0 -> x >> k,
                                          "sigmoid", "tanh": by table, act_table)

Layers are (w, b, act) with the activation names of network.qnet.

CNNs (fixfold) use ops instead: ("conv", w [o, c, k, k], b, act[, p]) with
the same accumulate / shift / saturate / activate per output pixel (stride 1;
p rows / columns of zeros on every side, default 0, as fixfold and qnet
version 4), ("pool", k) = k x k max pooling with stride k on the integers,
("flatten",) = channel-major as ONNX, ("dense", w, b, act). The input is the
flat vector seen as an image of `shape` (default 1 x 28 x 28: the 784 pixels;
a colour image is channel-major, as ONNX).
"""

import numpy as np


def to_fixed(x: np.ndarray, frac: int) -> np.ndarray:
    """Round to nearest (ties up) and saturate, as NN.Fixed.toFixed."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0)
    v = np.floor(np.clip(x * 2.0**frac + 0.5, -1e9, 1e9))
    return np.clip(v, -32768, 32767).astype(np.int64)


def leaky_shift(act: str) -> int:
    """"leaky<k>" -> k (slope 2^-k, k = 1..15)."""
    if act.startswith("leaky") and act[5:].isdigit() and 1 <= int(act[5:]) <= 15:
        return int(act[5:])
    raise ValueError(f"unknown activation {act!r} (none, relu, leaky1 .. leaky15)")


TABLE_ACTS = ("sigmoid", "tanh")


def check_act(act: str) -> None:
    """Raise ValueError unless act is none, relu, leaky<k>, sigmoid or tanh."""
    if act not in ("none", "relu") + TABLE_ACTS:
        leaky_shift(act)


def act_table(act: str, frac: int) -> np.ndarray:
    """Sigmoid / tanh table as fixfold Gen.Quant.actTable: 1024 entries over
    [-8, 8) in steps of 1/64, entry i = to_fixed(g(-8 + (i + 1/2) / 64)). The
    hardware and nncore use the table fixfold writes into network.qnet."""
    xc = -8.0 + (np.arange(1024) + 0.5) / 64.0
    return to_fixed(1.0 / (1.0 + np.exp(-xc)) if act == "sigmoid" else np.tanh(xc), frac)


def act_index(x: np.ndarray, frac: int) -> np.ndarray:
    """Table entry of raw inputs x (fixfold Gen.Quant.actIndex)."""
    one = 1 << frac
    off = np.clip(x + 8 * one, 0, 16 * one - 1)
    return off >> (frac - 6) if frac >= 6 else off << (6 - frac)


def activate_fixed(x: np.ndarray, act: str, frac: int = 8) -> np.ndarray:
    """On saturated integers, as NN.Fixed.activateQ (>> is floor for int64);
    sigmoid / tanh by table (act_table)."""
    if act == "none":
        return x
    if act == "relu":
        return np.maximum(x, 0)
    if act in TABLE_ACTS:
        return act_table(act, frac)[act_index(x, frac)]
    return np.where(x < 0, x >> leaky_shift(act), x)


def activate_float(x: np.ndarray, act: str) -> np.ndarray:
    if act == "none":
        return x
    if act == "relu":
        return np.maximum(x, 0)
    if act == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if act == "tanh":
        return np.tanh(x)
    return np.where(x < 0, x / 2.0 ** leaky_shift(act), x)


def golden_forward(layers, x: np.ndarray, frac: int) -> np.ndarray:
    """layers: [(w int64 [out, in], b int64 [out], act)]; x int64 [N, in]."""
    for w, b, act in layers:
        acc = (b << frac)[None, :] + x @ w.T
        x = activate_fixed(np.clip(acc >> frac, -32768, 32767), act, frac)
    return x


def quantize(params, frac: int):
    """params: [(w float [out, in], b float [out], act)] -> integer layers."""
    return [(to_fixed(w, frac), to_fixed(b, frac), act) for w, b, act in params]


def choose_frac(params, sample_x: np.ndarray) -> int:
    """Most fractional bits such that weights, biases and activations fit with
    2x headroom (as chooseFormat in nn/app/Train.hs, on the given samples)."""
    m = max(max(np.abs(w).max(), np.abs(b).max()) for w, b, _ in params)
    x = sample_x
    m = max(m, np.abs(x).max())
    for w, b, act in params:
        x = activate_float(x @ w.T + b, act)
        m = max(m, np.abs(x).max())
    fits = [f for f in range(4, 14) if 2 * m * 2.0**f < 32767]
    return fits[-1] if fits else 4


def golden_forward_ops(ops, x: np.ndarray, frac: int, chunk: int = 500, shape=(1, 28, 28)) -> np.ndarray:
    """ops: integer ops (see the module doc); x int64 [N, C*H*W] with shape = (C, H, W)."""
    if len(x) > chunk:
        return np.concatenate([golden_forward_ops(ops, x[i : i + chunk], frac, chunk, shape)
                               for i in range(0, len(x), chunk)])
    x = x.reshape(len(x), *shape)
    for op in ops:
        kind = op[0]
        if kind == "conv":
            _, w, b, act, *rest = op
            p = rest[0] if rest else 0
            if p:  # zero padding on every side
                x = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
            k = w.shape[2]
            win = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(2, 3))  # N C H' W' k k
            g = x.shape[1] // w.shape[1]  # groups (ONNX group): channel o reads group o // (O / g)
            if g == 1:
                acc = np.einsum("nchwij,ocij->nohw", win, w)
            else:
                o, cg = w.shape[0], w.shape[1]
                win = win.reshape(len(x), g, cg, *win.shape[2:])                       # N G C/G H' W' k k
                acc = np.einsum("ngchwij,gocij->ngohw", win, w.reshape(g, o // g, cg, k, k))
                acc = acc.reshape(len(x), o, *acc.shape[3:])
            acc = acc + (b << frac)[None, :, None, None]
            x = activate_fixed(np.clip(acc >> frac, -32768, 32767), act, frac)
        elif kind == "pool":
            k = op[1]
            n, c, h, w_ = x.shape
            x = x[:, :, : h // k * k, : w_ // k * k].reshape(n, c, h // k, k, w_ // k, k).max(axis=(3, 5))
        elif kind == "flatten":
            x = x.reshape(len(x), -1)
        elif kind == "dense":
            _, w, b, act = op
            acc = (b << frac)[None, :] + x @ w.T
            x = activate_fixed(np.clip(acc >> frac, -32768, 32767), act, frac)
        else:
            raise ValueError(f"unknown op {kind!r}")
    return x


def quantize_ops(ops, frac: int):
    return [(op[0], to_fixed(op[1], frac), to_fixed(op[2], frac), *op[3:]) if op[0] in ("conv", "dense") else op
            for op in ops]
