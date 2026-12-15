# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""mnist-train: train the MLP, report float and fixed-point accuracy, export ONNX.

    uv run mnist-train                       # 784-64-10, 10 epochs
    uv run mnist-train --hidden 128,32 --epochs 20 --no-export
    uv run mnist-train --extra ../build/cam_data/camera_train.csv --eval ../build/cam_data/camera_test.csv
    uv run mnist-train --conv 8,16 --hidden "" --frac 8   # CNN for fixfold (Conv3x3+ReLU+MaxPool2 x2, dense 10)

--extra adds training rows in the same CSV format (camera recordings from
hw/cam/test/cam_record.py or simulated ones from make_camsim.py); --eval reports float and
quantized accuracy on further test sets (e.g. the recorded iPad benchmark images).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mnist_mlp import fixed
from mnist_mlp.data import DATA_DIR, PROJECT_ROOT, load_csv, scale_pixels
from mnist_mlp.export import export_onnx
from mnist_mlp.model import CNN, MLP, save

OUT_DIR = PROJECT_ROOT / "pytorch" / "out"


def float_params(model: MLP):
    n = len(model.linear_layers())
    return [
        (
            lin.weight.detach().double().numpy(),
            lin.bias.detach().double().numpy(),
            model.act if i < n - 1 else "none",
        )
        for i, lin in enumerate(model.linear_layers())
    ]


def float_ops(model: CNN):
    """The CNN as float ops for fixed.quantize_ops / golden_forward_ops."""
    ops, mods = [], list(model.net)
    for i, m in enumerate(mods):
        acted = i + 1 < len(mods) and isinstance(mods[i + 1], (nn.ReLU, nn.LeakyReLU, nn.Sigmoid, nn.Tanh))
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            b = m.bias.detach().double().numpy() if m.bias is not None else np.zeros(m.weight.shape[0])
            ops.append(("conv" if isinstance(m, nn.Conv2d) else "dense", m.weight.detach().double().numpy(),
                        b, model.act if acted else "none"))
            if isinstance(m, nn.Conv2d) and m.padding != (0, 0):
                ops[-1] += (m.padding[0],)  # square padding (fixed.golden_forward_ops)
        elif isinstance(m, nn.MaxPool2d):
            ops.append(("pool", m.kernel_size))
        elif isinstance(m, nn.Flatten):
            ops.append(("flatten",))
    return ops


def accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    # first maximum wins, like the hardware's ARGMAX
    return float((np.argmax(logits, axis=1) == labels).mean())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, default=DATA_DIR / "mnist_train.csv")
    p.add_argument("--test", type=Path, default=DATA_DIR / "mnist_test.csv")
    p.add_argument("--conv", default="", help="CNN: channels per Conv3x3+ReLU+MaxPool2 stage, comma separated (default: none = MLP)")
    p.add_argument("--hidden", default="64", help="hidden layer sizes, comma separated (default 64)")
    p.add_argument("--act", default="relu", help="hidden activation: relu, leaky<k> (slope 2^-k, k = 1..15), sigmoid or tanh (the last two: CORE=stream only)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--rate", type=float, default=0.01, help="SGD learning rate (momentum 0.9)")
    p.add_argument("--cosine", action="store_true", help="learning rate falls along a cosine to 0 by the last epoch (stable last epoch)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--frac", type=int, help="fractional bits for the check (default: chosen like nn-train)")
    p.add_argument("--out", type=Path, default=OUT_DIR / "mnist_mlp", help="output path without suffix (.pt, .onnx)")
    p.add_argument("--no-export", action="store_true", help="skip the ONNX export")
    p.add_argument("--extra", type=Path, action="append", default=[],
                   help="more training rows (MNIST CSV format), repeatable")
    p.add_argument("--eval", type=Path, action="append", default=[],
                   help="more test sets (MNIST CSV format) to report, repeatable")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    sizes = [784] + [int(s) for s in args.hidden.split(",") if s] + [10]

    t0 = time.time()
    y_train, p_train = load_csv(args.train)
    y_test, p_test = load_csv(args.test)
    for extra in args.extra:
        y_e, p_e = load_csv(extra)
        print(f"  + {len(y_e)} training rows from {extra}")
        y_train, p_train = np.concatenate([y_train, y_e]), np.concatenate([p_train, p_e])
    evals = [(e.stem, *load_csv(e)) for e in args.eval]
    x_train = scale_pixels(p_train)
    x_test = scale_pixels(p_test)
    print(f"{len(y_train)} training / {len(y_test)} test samples ({time.time() - t0:.1f}s)")

    fixed.check_act(args.act)
    convs = [int(s) for s in args.conv.split(",") if s]
    model = CNN(convs, sizes[1:-1], args.act) if convs else MLP(sizes, args.act)
    opt = torch.optim.SGD(model.parameters(), lr=args.rate, momentum=0.9)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs) if args.cosine else None
    loss_fn = nn.CrossEntropyLoss()
    xt = torch.from_numpy(x_train).float()
    yt = torch.from_numpy(y_train)
    xv = torch.from_numpy(x_test).float()
    arch = model.arch if convs else str(sizes)
    print(f"Architecture {arch} ({args.act}, {sum(p.numel() for p in model.parameters())} parameters), {args.epochs} epochs, batch {args.batch}, rate {args.rate}, seed {args.seed}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(yt))
        total = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i : i + args.batch]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            acc = accuracy(model(xv).numpy(), y_test)
            more = "".join(f", {name} {100 * accuracy(model(torch.from_numpy(scale_pixels(pe)).float()).numpy(), ye):.2f}%"
                           for name, ye, pe in evals)
        print(f"  epoch {epoch:3d}: loss {total / len(yt):.4f}, test {100 * acc:.2f}%{more}")
        if sched:
            sched.step()

    # Fixed-point check with the hardware arithmetic (NN.Fixed.goldenForward)
    if convs:
        frac = args.frac if args.frac is not None else 8
        qops = fixed.quantize_ops(float_ops(model), frac)
        qforward = lambda x: fixed.golden_forward_ops(qops, x, frac)
    else:
        params = float_params(model)
        frac = args.frac if args.frac is not None else fixed.choose_frac(params, x_test[:500])
        qlayers = fixed.quantize(params, frac)
        qforward = lambda x: fixed.golden_forward(qlayers, x, frac)
    qout = qforward(fixed.to_fixed(x_test, frac))
    with torch.no_grad():
        facc = accuracy(model(xv).numpy(), y_test)
    print(f"Float accuracy     : {100 * facc:.2f}%")
    print(f"Quantized accuracy : {100 * accuracy(qout, y_test):.2f}%  (Q{16 - frac}.{frac}, 16 bit)"
          f"; first 1000: {100 * accuracy(qout[:1000], y_test[:1000]):.2f}%")
    for name, ye, pe in evals:
        qe = qforward(fixed.to_fixed(scale_pixels(pe), frac))
        print(f"Quantized {name:9s}: {100 * accuracy(qe, ye):.2f}%  ({len(ye)} rows)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pt = args.out.with_suffix(".pt")
    save(model, pt)
    print(f"Wrote {pt}")
    if not args.no_export:
        export_onnx(model, args.out.with_suffix(".onnx"), x_test[:256])


if __name__ == "__main__":
    main()
