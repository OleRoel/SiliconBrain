#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Ganze Kanaele des Suchnetzes streichen: Schleimpilz-Regel (Physarum, Tero et al., Science 2010)
gegen Magnitude-Pruning und gegen ein von Anfang an schmaleres Netz.

Gestrichen werden nur ganze Kanaele, weil nur das in fixfold Multiplizierer spart (einzelne Nullen
kosten im ROM ihren Takt; ungleich viele DCT-Muster je Kanal waeren keine gruppierte Faltung mehr):
  c1: Filter der ersten Faltung (je 9 MACs und 3 Eingaenge der 1x1-Faltung)
  c2: Ausgaenge der 1x1-Faltung (je 3*c1 Gewichte und 25 Eingaenge des Dense-Kopfs)

Verfahren (alle mit gleich vielen Epochen nach dem Start von --base):
  flow     jeder Kanal ist eine Roehre mit Leitfaehigkeit D (ein Faktor auf seinem Ausgang).
           Fluss Q = D * E|a| * |w_out|_1 (Aktivierung = Druck, abgehende Gewichte), normiert auf den
           Mittelwert der Schicht; dD/dt = f(Q) - D mit f(Q) = Q^mu / (1 + Q^mu). Was Fluss traegt,
           wird dicker, der Rest verschwindet. Nach --flow-epochs bleiben die Kanaele mit dem
           groessten D, D wird in die Gewichte gefaltet, dann Nachtraining.
  mag      Kanaele mit der kleinsten L1-Norm ihrer eingehenden Gewichte streichen, Nachtraining.
  scratch  das schmale Netz von Anfang an trainieren (Rezept von train_search, 12 Epochen).

    cd SiliconBrain/pytorch
    uv run python search/scripts/prune_search.py data               # einmal: Fenster wie realdct8
    uv run python search/scripts/prune_search.py run --method flow --c1 8 --c2 16 --seed 1 \\
        --out search/runs/prune/flow_8_16_s1
    uv run python search/scripts/hw_eval.py search/runs/prune/flow_8_16_s1.pt --margins 384
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_lib  # noqa: E402
import train_search as ts  # noqa: E402

from mnist_mlp import fixed  # noqa: E402
from mnist_mlp.data import DATA_DIR, PROJECT_ROOT, load_csv, scale_pixels  # noqa: E402
from mnist_mlp.train import float_ops  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
BASE = HERE / "runs" / "realdct8.pt"
DATA = PROJECT_ROOT / "build" / "prune" / "data.npz"
# das Rezept von realdct8 (README)
RECIPE = dict(scenes=15000, seed=42, hard=20, lmax=460.0, part=0, rows=0.4, letter_rows=0.5,
              more_letters=True, euro=0.0, real=str(HERE / "data" / "real_bal.npz"), real_p=0.15)


def build_data():
    ck = torch.load(BASE, map_location="cpu")
    cfg = ck["cfg"]
    r = RECIPE
    search_lib.configure(**cfg)
    t0 = time.time()
    with Pool(initializer=ts._init_train,
              initargs=(DATA_DIR / "mnist_train.csv", cfg, r["hard"], r["lmax"], r["part"], r["rows"],
                        r["letter_rows"], r["more_letters"], r["euro"], r["real"], r["real_p"])) as pool:
        parts = pool.map(ts.scene_job, [r["seed"] * 1_000_003 + i for i in range(r["scenes"])], chunksize=64)
    xw = np.concatenate([p[0] for p in parts]); yw = np.concatenate([p[1] for p in parts])
    yc, pc = load_csv(ts.CAM / "camera_train.csv")
    x = np.concatenate([xw, pc.astype(np.uint8)]); y = np.concatenate([yw, yc])
    ts._init(DATA_DIR / "mnist_test.csv", cfg, "test")
    val = [ts.scene_job(10**9 + i) for i in range(400)]
    xv = np.concatenate([p[0] for p in val]); yv = np.concatenate([p[1] for p in val])
    DATA.parent.mkdir(parents=True, exist_ok=True)
    np.savez(DATA, x=x.astype(np.uint8), y=y.astype(np.int64), xv=xv.astype(np.uint8), yv=yv.astype(np.int64))
    print(f"{len(y)} Trainingsfenster, {len(yv)} Validierung, {time.time() - t0:.0f} s -> {DATA}")


# --- Netz mit Leitfaehigkeiten (Gates) auf den Kanaelen ---------------------------------------

def gated_forward(model, x, g1=None, g2=None, stats=None):
    """model.net: Unflatten, Conv0, ReLU, Pool, Conv(DCT), ReLU, Pool, Flatten, Linear.
    g >= 0, daher relu(g*z) = g*relu(z): das Gate skaliert den Kanal hinter der ReLU."""
    n = model.net
    h = n[3](n[2](n[1](n[0](x))))                    # [B, c1, 13, 13]
    if stats is not None:
        stats["a1"] = h.detach().abs().mean((0, 2, 3))
    if g1 is not None:
        h = h * g1[None, :, None, None]
    h = n[6](n[5](n[4](h)))                          # [B, c2, 5, 5]
    if stats is not None:
        stats["a2"] = h.detach().abs().mean((0, 2, 3))
    if g2 is not None:
        h = h * g2[None, :, None, None]
    return n[8](n[7](h))


def out_norms(model):
    """|w_out|_1 je Kanal: c1 -> Gewichte der zweiten Faltung, c2 -> Gewichte des Dense-Kopfs."""
    w4 = model.net[4].weight.detach()                # [c2, c1, 3, 3]
    lin = model.net[8].weight.detach()               # [11, c2*25]
    c2 = w4.shape[0]
    return w4.abs().sum((0, 2, 3)), lin.abs().reshape(lin.shape[0], c2, 25).sum((0, 2))


def in_norms(model):
    """L1 der eingehenden Gewichte je Kanal (Filter-Pruning nach Li et al. 2017)."""
    w0 = model.net[1].weight.detach()                # [c1, 1, 3, 3]
    w4 = model.net[4].weight.detach()                # [c2, c1, 3, 3]
    return w0.abs().sum((1, 2, 3)), w4.abs().sum((1, 2, 3))


def shrink(model, keep1, keep2, g1=None, g2=None):
    """Neues schmales Net mit den Kanaelen keep1 (c1) und keep2 (c2); Gates in die Gewichte gefaltet."""
    keep1 = torch.as_tensor(sorted(keep1)); keep2 = torch.as_tensor(sorted(keep2))
    c2_old = model.net[4].bias.shape[0]
    m = ts.Net(channels=(len(keep1), len(keep2)), dct1=model.dct1)
    src, dst = model.net, m.net
    s1 = g1[keep1] if g1 is not None else torch.ones(len(keep1))
    s2 = g2[keep2] if g2 is not None else torch.ones(len(keep2))
    with torch.no_grad():
        # g1 hinter ReLU = Skalierung der eingehenden Gewichte und des Bias von Conv0
        dst[1].weight.copy_(src[1].weight[keep1] * s1[:, None, None, None])
        dst[1].bias.copy_(src[1].bias[keep1] * s1)
        coef = src[4].parametrizations.weight.original            # [c2, c1, K]
        dst[4].parametrizations.weight.original.copy_(coef[keep2][:, keep1] * s2[:, None, None])
        dst[4].bias.copy_(src[4].bias[keep2] * s2)
        lin = src[8].weight.reshape(11, c2_old, 25)[:, keep2].reshape(11, -1)
        dst[8].weight.copy_(lin); dst[8].bias.copy_(src[8].bias)
    return m


def batches(n, bs, gen):
    perm = torch.randperm(n, generator=gen)
    for i in range(0, n, bs):
        yield perm[i:i + bs]


def to_input(xu8):
    return xu8.float() / 252.45 + 0.01                        # == scale_pixels


def train(model, d, epochs, lr, seed, gates=None, flow=None, log=print):
    """SGD wie train_search. gates: dict name -> Tensor (D), flow: dict mit dt, mu; D folgt der Regel."""
    x, y = d["x"], d["y"]
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss()
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train(); tot = 0.0
        for idx in batches(len(y), 64, gen):
            xb = to_input(x[idx]); yb = y[idx]
            st = {} if flow else None
            g1 = gates.get("g1") if gates else None
            g2 = gates.get("g2") if gates else None
            opt.zero_grad()
            loss = loss_fn(gated_forward(model, xb, g1, g2, st), yb)
            loss.backward(); opt.step()
            tot += loss.item() * len(idx)
            if flow:
                o1, o2 = out_norms(model)
                for name, a, o in (("g1", st["a1"], o1), ("g2", st["a2"], o2)):
                    D = gates.get(name)
                    if D is None:
                        continue
                    Q = D * a * o
                    Q = Q / (Q.mean() + 1e-12)
                    f = Q ** flow["mu"] / (1 + Q ** flow["mu"])
                    D += flow["dt"] * (f - D)
                    D.clamp_(min=0.0)
        sched.step()
        msg = f"  epoch {ep}: loss {tot / len(y):.4f} ({time.time() - t0:.0f} s)"
        if gates:
            for name, D in gates.items():
                msg += f"  {name} " + " ".join(f"{v:.2f}" for v in sorted(D.tolist(), reverse=True))
        log(msg)


def evaluate(model, d):
    qops = fixed.quantize_ops(float_ops(ts.hw_net(model.eval())), 8)
    yct, pct = load_csv(ts.CAM / "camera_test.csv")
    q = fixed.golden_forward_ops(qops, fixed.to_fixed(scale_pixels(pct), 8), 8).argmax(1)
    xv, yv = d["xv"].numpy(), d["yv"].numpy()
    qv = fixed.golden_forward_ops(qops, fixed.to_fixed(scale_pixels(xv), 8), 8).argmax(1)
    dig = yv != search_lib.BG
    return {"camera_test": float((q == yct).mean()), "val_digits": float((qv[dig] == yv[dig]).mean()),
            "val_bg": float((qv[~dig] == search_lib.BG).mean())}


def run(a):
    z = np.load(DATA)
    d = {k: torch.from_numpy(z[k]) for k in ("x", "y", "xv", "yv")}
    ck = torch.load(BASE, map_location="cpu")
    torch.manual_seed(a.seed)
    log_lines = []

    def log(s):
        print(s, flush=True); log_lines.append(s)

    base, _cfg = ts.load_model(BASE)
    C1, C2 = base.net[1].weight.shape[0], base.net[4].bias.shape[0]
    log(f"{a.method}: c1 {C1} -> {a.c1}, c2 {C2} -> {a.c2}, seed {a.seed}")
    if a.method == "scratch":
        model = ts.Net(channels=(a.c1, a.c2), dct1=base.dct1)
        train(model, d, a.scratch_epochs, 0.01, a.seed, log=log)
    elif a.method == "mag":
        n1, n2 = in_norms(base)
        keep1 = torch.argsort(n1, descending=True)[:a.c1].tolist()
        keep2 = torch.argsort(n2, descending=True)[:a.c2].tolist()
        model = shrink(base, keep1, keep2)
        log(f"  behalten c1 {sorted(keep1)}, c2 {sorted(keep2)}")
        train(model, d, a.flow_epochs + a.tune_epochs, a.lr, a.seed, log=log)
    elif a.method == "flow":
        model = base
        gates = {}
        if a.c1 < C1:
            gates["g1"] = torch.ones(C1)
        if a.c2 < C2:
            gates["g2"] = torch.ones(C2)
        train(model, d, a.flow_epochs, a.lr, a.seed, gates=gates, flow={"dt": a.dt, "mu": a.mu}, log=log)
        g1, g2 = gates.get("g1"), gates.get("g2")
        keep1 = torch.argsort(g1, descending=True)[:a.c1].tolist() if g1 is not None else list(range(C1))
        keep2 = torch.argsort(g2, descending=True)[:a.c2].tolist() if g2 is not None else list(range(C2))
        log(f"  behalten c1 {sorted(keep1)}, c2 {sorted(keep2)}")
        model = shrink(model, keep1, keep2, g1, g2)
        train(model, d, a.tune_epochs, a.lr, a.seed + 1, log=log)
    else:
        raise SystemExit(f"unbekanntes Verfahren {a.method}")

    res = evaluate(model, d)
    log(f"Q8.8: camera_test {100 * res['camera_test']:.2f} %, val Ziffern {100 * res['val_digits']:.2f} %, "
        f"Hintergrund {100 * res['val_bg']:.2f} %")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": ck["cfg"], "channels": (a.c1, a.c2),
                "dct1": base.dct1}, a.out.with_suffix(".pt"))
    a.out.with_suffix(".json").write_text(json.dumps({**vars(a), "out": str(a.out), **res}, indent=1))
    a.out.with_suffix(".log").write_text("\n".join(log_lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    r = sub.add_parser("run")
    r.add_argument("--method", choices=("flow", "mag", "scratch"), required=True)
    r.add_argument("--c1", type=int, default=8)
    r.add_argument("--c2", type=int, default=32)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--flow-epochs", type=int, default=2)
    r.add_argument("--tune-epochs", type=int, default=4)
    r.add_argument("--scratch-epochs", type=int, default=12)
    r.add_argument("--lr", type=float, default=0.005)
    r.add_argument("--dt", type=float, default=0.002, help="Schritt der Leitfaehigkeit pro Batch")
    r.add_argument("--mu", type=float, default=2.0, help="Exponent in f(Q) = Q^mu / (1 + Q^mu)")
    r.add_argument("--threads", type=int, default=0)
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "data":
        build_data()
    else:
        if a.threads:
            torch.set_num_threads(a.threads)
        run(a)


if __name__ == "__main__":
    main()
