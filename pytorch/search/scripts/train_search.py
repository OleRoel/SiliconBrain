#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""CNN mit 11 Klassen (0..9 + Hintergrund) fuer die Fenstersuche trainieren.

Gleiche Form wie das Board-CNN (conv 8 -> pool -> conv 16 -> pool -> dense), nur 11 Ausgaenge.
Trainingsdaten: Fenster aus synthetischen Szenen mit MNIST-*Trainings*ziffern (alle positiven
Fenster, dazu harte Negative = Fenster, die eine Ziffer schneiden, und zufaellige Negative),
plus die echten Kamerabilder camera_train.csv (zentriert, MNIST-Groesse) als Positive.
Fenster mit zu wenig Kontrast lernt das Netz nicht (die Hardware markiert sie ohnehin).

    cd SiliconBrain/pytorch && uv run python search/scripts/train_search.py --scenes 15000 \
        --out search/runs/s42
"""
import argparse
import json  # noqa: F401
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_lib  # noqa: E402
from search_lib import BG, make_scene, scene_windows  # noqa: E402

from mnist_mlp import fixed  # noqa: E402
from mnist_mlp.data import DATA_DIR, PROJECT_ROOT, load_csv, scale_pixels  # noqa: E402
from mnist_mlp.export import export_onnx  # noqa: E402
from mnist_mlp.model import init_weight  # noqa: E402
from mnist_mlp.train import float_ops  # noqa: E402

CAM = PROJECT_ROOT / "build" / "cam_data"
_Y = _P = None


def _init(csv, cfg=None, letters="train"):
    global _Y, _P
    _Y, _P = load_csv(csv)
    if cfg is not None:
        search_lib.configure(**cfg)
    if search_lib.DISTRACT:
        search_lib.set_letters(search_lib.load_letters(letters))


def scene_job(seed):
    rng = np.random.default_rng(seed)
    dist = []
    rows = rng.random() < search_lib.ROWS
    img, gts = make_scene(rng, _Y, _P, int(rng.integers(0, 5)), lmax=search_lib.LMAX, distract_out=dist,
                          rows=rows)
    v, low, bw, box, lab = scene_windows(img, gts)
    ok = ~low & (lab >= 0)
    pos = np.nonzero(ok & (lab != BG))[0]
    neg = ok & (lab == BG)
    hard = np.zeros_like(neg)
    for (_d, _cx, _cy, _L, x0, y0, x1, y1) in gts:  # Fenster, die die Ziffer schneiden
        hard |= (box[:, 0] < x1) & (x0 < box[:, 2]) & (box[:, 1] < y1) & (y0 < box[:, 3])
    dis = np.zeros_like(neg)
    for (x0, y0, x1, y1) in dist:                    # Fenster auf Buchstaben / Symbolen / Kritzeln
        dis |= (box[:, 0] < x1) & (x0 < box[:, 2]) & (box[:, 1] < y1) & (y0 < box[:, 3])
    part = np.zeros_like(neg)                        # Ausschnitte zu grosser Ziffern (L >= 32 B)
    for (_d, _cx, _cy, L, x0, y0, x1, y1) in gts:
        part |= ((box[:, 0] < x1) & (x0 < box[:, 2]) & (box[:, 1] < y1) & (y0 < box[:, 3])
                 & (L >= 32 * bw))
    pn = np.nonzero(neg & part)[0]
    hard &= ~part
    hn = np.nonzero(neg & hard)[0]
    dn = np.nonzero(neg & dis & ~hard)[0]
    rn = np.nonzero(neg & ~hard & ~dis)[0]
    nh = search_lib.N_HARD
    npart = search_lib.N_PART
    pick = np.concatenate([pos, rng.choice(hn, min(len(hn), nh), replace=False),
                           rng.choice(pn, min(len(pn), npart), replace=False),
                           rng.choice(dn, min(len(dn), 4 * len(dist)), replace=False),
                           rng.choice(rn, min(len(rn), 4), replace=False)])
    return v[pick], lab[pick]


def _init_train(csv, cfg, hard, lmax, part=0, rows=0.0, letter_rows=0.0, more_letters=False, euro=0.0, real="", real_p=0.0):
    search_lib.EURO = euro
    if real:
        search_lib.set_real(real, real_p)
    search_lib.ROWS = rows
    search_lib.LETTER_ROWS = letter_rows
    search_lib.MORE_LETTERS = more_letters
    search_lib.N_HARD = hard
    search_lib.N_PART = part
    search_lib.LMAX = lmax
    _init(csv, cfg, "train")


class DCTWeight(nn.Module):
    """Parametrisierung eines 3x3-Faltungsgewichts durch K DCT-Koeffizienten je Kanalpaar
    (Basis wie out/dct/scripts/dct_train.py, Zickzack, orthonormal): weight = sum_k coef_k * b_k."""

    def __init__(self, keep, n=3):
        super().__init__()
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "out" / "dct" / "scripts"))
        from dct_train import dct_basis
        self.register_buffer("basis", dct_basis(n, keep))

    def forward(self, coef):
        return torch.einsum("ock,kij->ocij", coef, self.basis)

    def right_inverse(self, w):
        return torch.einsum("ocij,kij->ock", w, self.basis)


class Net(nn.Module):
    """Wie mnist_mlp.model.CNN([8, 16], []), aber 11 Ausgaenge (float_ops braucht .net/.act).
    dct1 > 0: die zweite Faltung hat nur dct1 DCT-Koeffizienten je Kanalpaar (Board: 3)."""

    def __init__(self, n_out=11, channels=(8, 16), dct1=0):
        super().__init__()
        c1, c2 = channels
        self.act = "relu"
        self.sizes = [784, n_out]
        self.arch = f"c{c1}k3-relu-pool2-c{c2}k3-relu-pool2-{c2 * 25}-{n_out}"
        self.net = nn.Sequential(nn.Unflatten(1, (1, 28, 28)),
                                 nn.Conv2d(1, c1, 3), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(c1, c2, 3), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Flatten(), nn.Linear(c2 * 25, n_out))
        for m in self.net:
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                init_weight(m.weight, "relu"); nn.init.zeros_(m.bias)
        self.dct1 = dct1
        if dct1:
            import math
            from torch.nn.utils import parametrize
            conv = self.net[4]
            parametrize.register_parametrization(conv, "weight", DCTWeight(dct1))
            with torch.no_grad():   # Varianz wie He trotz Projektion auf dct1 von 9 Basisbildern
                conv.parametrizations.weight.original.mul_(math.sqrt(9 / dct1))

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=15000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pad", action="store_true", help="Fenster ueber den Bildrand (aussen Papier)")
    ap.add_argument("--center", action="store_true", help="pro Fenster zentrieren (Feeder 2b)")
    ap.add_argument("--stride", default="", help="z. B. 16:2,8:4,4:4,2:5 (Bloecke)")
    ap.add_argument("--levels", default="", help="Blockgroessen, z. B. 24,16,8,4,2")
    ap.add_argument("--distract", action="store_true",
                    help="Buchstaben (EMNIST ohne ziffernaehnliche), Symbole, Kritzel als Hintergrund")
    ap.add_argument("--hard", type=int, default=10, help="harte Negative pro Szene (Fenster auf Ziffern)")
    ap.add_argument("--part", type=int, default=0,
                    help="Ausschnitte zu grosser Ziffern (L >= 32 B) als Hintergrund pro Szene")
    ap.add_argument("--lmax", type=float, default=420.0, help="groesste Ziffer in den Szenen (px)")
    ap.add_argument("--rows", type=float, default=0.0, help="Anteil der Szenen mit dicht stehenden Ziffernreihen")
    ap.add_argument("--letter-rows", type=float, default=0.0,
                    help="Anteil der Reihen mit Buchstaben (halb gemischt, halb Woerter)")
    ap.add_argument("--more-letters", action="store_true", help="mehr Ablenker pro Szene, vor allem Buchstaben")
    ap.add_argument("--euro", type=float, default=0.0, help="Anteil der 1en/7en in europaeischer Schreibweise")
    ap.add_argument("--real", default="", help="echte Ziffern (npz von real_glyphs.py)")
    ap.add_argument("--real-p", type=float, default=0.1, help="Anteil der Ziffern aus --real")
    ap.add_argument("--channels", default="8,16", help="Filter der beiden Faltungen")
    ap.add_argument("--dct1", type=int, default=0, help="DCT-Koeffizienten der zweiten Faltung (0 = voll)")
    a = ap.parse_args()
    cfg = {"pad": a.pad, "center": a.center,
           "stride": {int(k): int(v) for k, v in (t.split(":") for t in a.stride.split(",") if t)},
           "levels": [int(b) for b in a.levels.split(",") if b] or None, "distract": a.distract}
    search_lib.N_HARD = a.hard
    search_lib.N_PART = a.part
    search_lib.LMAX = a.lmax
    search_lib.ROWS = a.rows
    search_lib.LETTER_ROWS = a.letter_rows
    search_lib.MORE_LETTERS = a.more_letters
    search_lib.EURO = a.euro
    search_lib.configure(**cfg)
    print(f"Variante {cfg}, {search_lib.window_count()} Fenster pro Bild", flush=True)

    t0 = time.time()
    with Pool(initializer=_init_train, initargs=(DATA_DIR / "mnist_train.csv", cfg, a.hard, a.lmax, a.part, a.rows, a.letter_rows, a.more_letters, a.euro, a.real, a.real_p)) as pool:
        parts = pool.map(scene_job, [a.seed * 1_000_003 + i for i in range(a.scenes)], chunksize=64)
    xw = np.concatenate([p[0] for p in parts]); yw = np.concatenate([p[1] for p in parts])
    yc, pc = load_csv(CAM / "camera_train.csv")
    x = np.concatenate([xw, pc.astype(np.uint8)]); y = np.concatenate([yw, yc])
    print(f"{a.scenes} Szenen: {len(yw)} Fenster ({(yw != BG).sum()} Ziffern, {(yw == BG).sum()} Hintergrund)"
          f" + {len(yc)} Kamerabilder, {time.time() - t0:.0f} s", flush=True)

    # Validierung: eigene Szenen (andere Seeds, Testziffern)
    _init(DATA_DIR / "mnist_test.csv", cfg, "test")
    val = [scene_job(10**9 + i) for i in range(400)]
    xv = np.concatenate([p[0] for p in val]); yv = np.concatenate([p[1] for p in val])

    torch.manual_seed(a.seed)
    channels = tuple(int(c) for c in a.channels.split(","))
    model = Net(channels=channels, dct1=a.dct1)
    xt = torch.from_numpy(scale_pixels(x)).float(); yt = torch.from_numpy(y)
    xvt = torch.from_numpy(scale_pixels(xv)).float()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(yt)); tot = 0.0
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            opt.zero_grad(); loss = loss_fn(model(xt[idx]), yt[idx]); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(xvt).argmax(1).numpy()
        d = yv != BG
        print(f"  epoch {ep:2d}: loss {tot / len(yt):.4f}, val Ziffern {100 * (pv[d] == yv[d]).mean():.2f}%, "
              f"Hintergrund {100 * (pv[~d] == BG).mean():.2f}%  ({time.time() - t0:.0f}s)", flush=True)

    qops = fixed.quantize_ops(float_ops(model), 8)
    yct, pct = load_csv(CAM / "camera_test.csv")
    q = fixed.golden_forward_ops(qops, fixed.to_fixed(scale_pixels(pct), 8), 8).argmax(1)
    qv = fixed.golden_forward_ops(qops, fixed.to_fixed(scale_pixels(xv), 8), 8).argmax(1)
    print(f"Q8.8 camera_test (echte Kamera, 1000): {100 * (q == yct).mean():.2f}% richtig, "
          f"{100 * (q == BG).mean():.2f}% als Hintergrund")
    print(f"Q8.8 val-Fenster: Ziffern {100 * (qv[d] == yv[d]).mean():.2f}%, Hintergrund {100 * (qv[~d] == BG).mean():.2f}%")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "channels": channels, "dct1": a.dct1},
               a.out.with_suffix(".pt"))
    export_onnx(model, a.out.with_suffix(".onnx"), scale_pixels(pct[:256]))
    print(f"-> {a.out.with_suffix('.pt')}, {a.out.with_suffix('.onnx')}")


class Separable(nn.Module):
    """Die Hardware-Form eines Netzes mit DCT-parametrisierter zweiter Faltung (--dct1 K): conv0 ->
    ReLU -> pool -> depthwise 3x3 (group c1) mit den ganzzahligen Basismustern P_k (0 / +-1) ->
    1x1-Faltung c1*K -> c2 mit den Koeffizienten c_k * s_k (b_k = s_k * P_k) -> ReLU -> pool -> dense.
    So erzeugt fixfold fuer die Basismuster keine Multiplizierer (export_dct_sep.py)."""

    def __init__(self, c1, c2, k, n_out):
        super().__init__()
        self.act = "relu"
        self.sizes = [784, n_out]
        self.arch = f"c{c1}k3-relu-pool2-dw{c1}x{k}k3-c{c2}k1-relu-pool2-{c2 * 25}-{n_out}"
        self.net = nn.Sequential(
            nn.Unflatten(1, (1, 28, 28)),
            nn.Conv2d(1, c1, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c1 * k, 3, groups=c1, bias=False),
            nn.Conv2d(c1 * k, c2, 1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(c2 * 25, n_out))

    def forward(self, x):
        return self.net(x)


def separable(model):
    """Net mit dct1 > 0 -> Separable mit denselben Gewichten (float gleich bis auf Rundung)."""
    k = model.dct1
    conv = model.net[4]
    basis = conv.parametrizations.weight[0].basis.double()             # [K, 3, 3]
    coef = conv.parametrizations.weight.original.detach().double()    # [c2, c1, K]
    s = basis.abs().amax(dim=(1, 2))
    P = torch.round(basis / s[:, None, None])
    assert torch.allclose(P * s[:, None, None], basis), "Basis nicht ganzzahlig"
    c2, c1 = coef.shape[:2]
    m = Separable(c1, c2, k, model.net[-1].out_features)
    conv0, dw, pw, lin = m.net[1], m.net[4], m.net[5], m.net[9]
    with torch.no_grad():
        conv0.weight.copy_(model.net[1].weight); conv0.bias.copy_(model.net[1].bias)
        dw.weight.copy_(P.float().repeat(c1, 1, 1).unsqueeze(1))       # [c1*K, 1, 3, 3], o = ch*K + k
        pw.weight.copy_((coef * s[None, None, :]).reshape(c2, c1 * k, 1, 1).float())
        pw.bias.copy_(conv.bias)
        lin.weight.copy_(model.net[-1].weight); lin.bias.copy_(model.net[-1].bias)
    return m.eval()


def hw_net(model):
    """Das Netz so, wie fixfold es in Hardware rechnet (fuer float_ops / das Hardware-Modell)."""
    return separable(model) if model.dct1 else model


def load_model(path):
    """-> (Net, cfg) aus einer .pt von train_search (auch der erste Lauf: nur Gewichte)."""
    ck = torch.load(path, map_location="cpu")
    if "state_dict" not in ck:
        ck = {"state_dict": ck, "cfg": {}}
    model = Net(channels=tuple(ck.get("channels", (8, 16))), dct1=ck.get("dct1", 0))
    model.load_state_dict(ck["state_dict"]); model.eval()
    return model, ck["cfg"]


if __name__ == "__main__":
    main()
