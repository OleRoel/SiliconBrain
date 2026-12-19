#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Das Suchnetz in 8 Bit (fixfold --bits 8 --frac 7, Q1.7), ohne Nachtraining.

ReLU und Max-Pooling vertauschen mit positiven Faktoren je Kanal. Eingabe, Aktivierungen und
Gewichte lassen sich deshalb so skalieren, dass sie die 8 Bit ausfuellen; das Netz bleibt (bis auf
die Rundung) dasselbe. Die Logits bekommen einen gemeinsamen Faktor: 16 Schritte = 1,0 (cam_search
schiebt den Vorsprung um SCORE_SHL = 4 nach Q8.8). Eingabetabelle: NORM8 (Pixel 255 = 127).

    cd SiliconBrain/pytorch
    uv run python search/scripts/quant8.py make MODEL.pt WINDOWS.npz OUT.onnx
        # WINDOWS.npz: x = Fenster [N, 784], Pixel 0..255 (Kalibrierung)
        # -> OUT.onnx, OUT_golden.txt (23 Fenster von echten Blaettern, fuer make bitstream)
    uv run python search/scripts/quant8.py tb OUT.onnx QUADS.pgm DIR [--margin 384]
        # wie hw_model.py: quads/levels/trace/dets.txt fuer cam_search_tb (-gNNFRAC=7), Vorsprung Q8.8
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hw_model  # noqa: E402
import search_lib  # noqa: E402

FRAC, UNIT, SHL = 7, 16, 4
LIM = 127 / 2 ** FRAC
BASIS_SHIFT, PCT = 2, 0.9999      # Muster * 2^-2; Aktivierungen: dieses Quantil fuellt den Bereich
PIX = np.arange(256) / 252.45 + 0.01
NORM8 = np.array([(254 * (10000 * v + 25245) + 2575245) // 5150490 for v in range(256)], np.int64)


def params(model):
    from train_search import separable
    n = separable(model).net
    g = lambda t: t.detach().double()  # noqa: E731
    return dict(w1=g(n[1].weight), b1=g(n[1].bias), P=g(n[4].weight), w2=g(n[5].weight), b2=g(n[5].bias),
                w3=g(n[9].weight), b3=g(n[9].bias))


def quantize(p, x):
    """Gewichte als ganze Zahlen (8 Bit), kalibriert auf den Eingaben x [N, 1, 28, 28]."""
    c1 = p["w1"].shape[0]
    K = p["P"].shape[0] // c1
    h1 = F.relu(F.conv2d(x, p["w1"], p["b1"]))
    d = F.conv2d(F.max_pool2d(h1, 2), p["P"], groups=c1)
    h2 = F.relu(F.conv2d(d, p["w2"], p["b2"]))

    def q(t):
        return torch.from_numpy(np.quantile(t.transpose(0, 1).flatten(1).numpy(), PCT, axis=1)).clamp(min=1e-9)
    s0 = LIM / PIX[255]
    a = torch.minimum(LIM / q(h1), LIM * s0 / p["w1"].abs().amax((1, 2, 3)))
    a = torch.minimum(a, LIM / p["b1"].abs().clamp(min=1e-9))
    a = torch.minimum(a, LIM * 2 ** BASIS_SHIFT / q(d.abs()).view(c1, K).amax(1))
    ak = a.repeat_interleave(K) * 2.0 ** -BASIS_SHIFT
    e = torch.minimum(LIM / q(h2), LIM / (p["w2"].abs()[:, :, 0, 0] / ak).amax(1))
    e = torch.minimum(e, LIM / p["b2"].abs().clamp(min=1e-9))
    u, L = 2.0 ** FRAC, UNIT
    per = p["w3"].shape[1] // len(e)
    k = dict(w1=(u * a / s0)[:, None, None, None], b1=u * a, P=u * 2.0 ** -BASIS_SHIFT,
             w2=u * e[:, None, None, None] / ak[None, :, None, None], b2=u * e,
             w3=(L / e.repeat_interleave(per))[None, :], b3=L)
    r = {n: torch.floor(p[n] * k[n] + 0.5) for n in p}
    for n, t in r.items():
        over = int(((t > 127) | (t < -128)).sum())
        if over:
            print(f"{n}: {over} von {t.numel()} Gewichten begrenzt")
    return {n: t.clamp(-128, 127) for n, t in r.items()}


def forward(q, x):
    """x int [N, 784] -> Ausgaenge (int64), wie fixfold --bits 8 --frac 7 (exakt in float64)."""
    u = 2.0 ** FRAC
    x = torch.as_tensor(np.asarray(x), dtype=torch.float64).view(-1, 1, 28, 28)
    h = F.max_pool2d(torch.clamp(torch.floor(F.conv2d(x, q["w1"], q["b1"] * u) / u), 0, 127), 2)
    h = torch.clamp(torch.floor(F.conv2d(h, q["P"], groups=q["w1"].shape[0]) / u), -128, 127)
    h = F.max_pool2d(torch.clamp(torch.floor(F.conv2d(h, q["w2"], q["b2"] * u) / u), 0, 127), 2).flatten(1)
    return torch.clamp(torch.floor((h @ q["w3"].T + q["b3"] * u) / u), -32768, 32767).numpy().astype(np.int64)


def load(onnx_path):
    """Die ganzen Gewichte aus dem ONNX (die Initialisierer von Conv / Gemm in Reihenfolge)."""
    import onnx
    from onnx import numpy_helper
    g = onnx.load(str(onnx_path)).graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    ts = [init[i] for n in g.node if n.op_type in ("Conv", "Gemm") for i in n.input[1:] if i in init and init[i].any()]
    names = ["w1", "b1", "P", "w2", "b2", "w3", "b3"]
    assert len(ts) == len(names), [t.shape for t in ts]
    q = {n: torch.from_numpy(t.astype(np.float64)) * 2 ** FRAC for n, t in zip(names, ts)}
    assert all((t == t.round()).all() and t.abs().max() <= 128 for t in q.values()), "keine 8-Bit-Gewichte"
    return q


def quads(pgm):
    d = Path(pgm).read_bytes()
    n = hw_model.QW * hw_model.QH
    return np.frombuffer(d, ">u2", offset=len(d) - 2 * n).reshape(hw_model.QH, hw_model.QW).astype(np.int64)


def search(q8, q, margin=384, threshold=96, trace=None):
    """hw_model.search mit dem 8-Bit-Netz; Vorspruenge in Q8.8."""
    hw_model.NORM = NORM8
    return hw_model.search(q, None, lambda x: forward(q8, x) << SHL, margin=margin, threshold=threshold, trace=trace)


def make(a):
    from train_search import Separable, load_model
    from mnist_mlp.export import export_onnx
    model, _ = load_model(a.model)
    p = params(model)
    x = np.load(a.windows)["x"]
    x = x[np.sort(np.random.default_rng(1).choice(len(x), min(6000, len(x)), replace=False))]
    q = quantize(p, torch.from_numpy(PIX[x]).view(-1, 1, 28, 28))
    m = Separable(p["w1"].shape[0], p["w2"].shape[0], p["P"].shape[0] // p["w1"].shape[0], p["w3"].shape[0])
    with torch.no_grad():
        for i, n in ((1, "1"), (5, "2"), (9, "3")):
            m.net[i].weight.copy_((q["w" + n] / 2 ** FRAC).float())
            m.net[i].bias.copy_((q["b" + n] / 2 ** FRAC).float())
        m.net[4].weight.copy_((q["P"] / 2 ** FRAC).float())
    # 23 gerechnete Fenster echter Blaetter als Pruefvektoren
    hw_model.NORM = NORM8
    xs = []
    for s in ("r010", "r014"):
        for B in (8, 4):
            win, _ = hw_model.level_windows(quads(Path(__file__).resolve().parents[1] / "grabs/real" / f"{s}.pgm"), B)
            v, low = hw_model.preprocess(win)
            xs.append(v[~low])
    xs = np.concatenate(xs)
    xs = xs[np.linspace(0, len(xs) - 1, 23).astype(int)]
    export_onnx(m.eval(), a.out, (xs / 2 ** FRAC).astype(np.float32))
    assert all((load(a.out)[n] == q[n]).all() for n in q)
    ys = forward(q, xs)
    a.out.with_name(a.out.stem + "_golden.txt").write_text(
        f"# 23 windows of real sheets (quant8.py), Q1.7\nbits 8\nfrac {FRAC}\nhash 0x0\ninputs 784\noutputs {ys.shape[1]}\n"
        f"lanes 1\ncycles 0\nvectors {len(xs)}\n" + "".join(
            "in " + " ".join(map(str, i)) + "\nout " + " ".join(map(str, o)) + f" argmax {int(np.argmax(o))}\n"
            for i, o in zip(xs.tolist(), ys.tolist())))


def tb(a):
    q8, q = load(a.onnx), quads(a.pgm)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "quads.txt").write_text("".join(f"{v}\n" for v in q.ravel()))
    with open(a.out / "levels.txt", "w") as f:
        for li, B in enumerate(search_lib.LEVELS):
            f.writelines(f"{li} {k} {v}\n" for k, v in enumerate(hw_model.level(q, B).ravel()))
    trace = []
    dets = search(q8, q, a.margin, a.threshold, trace)
    (a.out / "trace.txt").write_text("".join(f"{t} {m}\n" for t, m in trace))
    lv = {B: i for i, B in enumerate(search_lib.LEVELS)}
    (a.out / "dets.txt").write_text("".join(f"{d} {lv[B]} {cx} {cy} {sc}\n" for d, cx, cy, _s, sc, B in dets))
    print(f"{len(trace)} Fenster gerechnet, {len(dets)} Treffer: {dets}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    s = sub.add_parser("make")
    for n in ("model", "windows", "out"):
        s.add_argument(n, type=Path)
    s.set_defaults(f=make)
    s = sub.add_parser("tb")
    for n in ("onnx", "pgm", "out"):
        s.add_argument(n, type=Path)
    s.add_argument("--margin", type=int, default=384)
    s.add_argument("--threshold", type=int, default=96)
    s.set_defaults(f=tb)
    a = ap.parse_args()
    # die Suche, wie cam_search sie rechnet (alle Netze seit realdct8 sind so trainiert)
    search_lib.configure(pad=True, levels=(24, 16, 8, 4, 2), stride={24: 2, 16: 2, 8: 4, 4: 4, 2: 5})
    a.f(a)


if __name__ == "__main__":
    main()
