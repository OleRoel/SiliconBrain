#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Fenstersuche auswerten: alle ~5000 Fenster pro Szene durch das Netz in Q8.8 (Hardware-Arithmetik,
bit-gleich mit fixed.golden_forward_ops), Treffer zusammenfassen, mit der Wahrheit vergleichen.

Erkennung: Fenster mit argmax != Hintergrund und Vorsprung (Logit der Ziffer minus naechstbester
Logit, Q8.8) >= --margin. Fenster mit zu wenig Kontrast zaehlen als Hintergrund (wie das
no-digit-Flag der Hardware). Zusammenfassen: gierig nach Vorsprung, ein Treffer unterdrueckt
andere, deren Mitte naeher als die halbe Ziffergroesse (20 B) liegt.
Zuordnung: Treffer gehoert zu einer Ziffer, wenn seine Mitte hoechstens L/2 neben ihrer liegt und
seine Groesse 20 B zwischen L/2 und 2 L ist. "Erreichbar": mindestens ein Fenster ist fuer die
Ziffer positiv (sonst liegt sie zu nah am Rand fuer ihre Stufe).

    cd SiliconBrain/pytorch && uv run python search/scripts/eval_search.py search/runs/s42.pt \
        [--scenes 500] [--margin 640] [--png DIR]
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_lib  # noqa: E402
from search_lib import BG, GRID, H, W, make_scene, positions, scene_windows, window_count, window_labels  # noqa: E402
from train_search import load_model  # noqa: E402

from mnist_mlp import fixed  # noqa: E402
from mnist_mlp.data import DATA_DIR, load_csv, scale_pixels  # noqa: E402
from mnist_mlp.train import float_ops  # noqa: E402

FRAC = 8


def q_forward(qops, xq):
    """Q8.8-Vorwaertsrechnung in float64 (ganzzahlig exakt), wie fixed.golden_forward_ops."""
    x = torch.from_numpy(xq.astype(np.float64)).view(-1, 1, GRID, GRID)
    for op in qops:
        if op[0] == "conv":
            _, w, b, act = op[:4]
            acc = F.conv2d(x, torch.from_numpy(w.astype(np.float64)), groups=x.shape[1] // w.shape[1]) \
                + torch.from_numpy((b << FRAC).astype(np.float64))[None, :, None, None]
            x = torch.clamp(torch.floor(acc / 2 ** FRAC), -32768, 32767)
            if act == "relu":
                x = torch.clamp(x, min=0)
        elif op[0] == "pool":
            x = F.max_pool2d(x, op[1])
        elif op[0] == "flatten":
            x = x.flatten(1)
        elif op[0] == "dense":
            _, w, b, act = op
            acc = x @ torch.from_numpy(w.astype(np.float64)).T + torch.from_numpy((b << FRAC).astype(np.float64))
            x = torch.clamp(torch.floor(acc / 2 ** FRAC), -32768, 32767)
            if act == "relu":
                x = torch.clamp(x, min=0)
    return x.numpy().astype(np.int64)


def detect(logits, low, b, box, margin):
    pred = logits.argmax(1)
    top = logits[np.arange(len(pred)), pred]
    other = logits.copy(); other[np.arange(len(pred)), pred] = np.iinfo(np.int64).min
    score = top - other.max(1)
    keep = (pred != BG) & ~low & (score >= margin)
    idx = np.nonzero(keep)[0]
    idx = idx[np.argsort(-score[idx], kind="stable")]
    cx = (box[:, 0] + box[:, 2]) / 2; cy = (box[:, 1] + box[:, 3]) / 2; sz = 20.0 * b
    dets = []
    for i in idx:
        if all(abs(cx[i] - cx[j]) >= 0.5 * max(sz[i], sz[j]) or abs(cy[i] - cy[j]) >= 0.5 * max(sz[i], sz[j])
               for j in dets):
            dets.append(i)
    return [(int(pred[i]), float(cx[i]), float(cy[i]), float(sz[i]), int(score[i]), int(b[i])) for i in dets]


def match(dets, gts):
    """-> (pro Ziffer: 'ok' / 'falsch' / 'fehlt', Zahl der Fehlalarme)."""
    used = set(); res = []
    for (d, gx, gy, L, *_b) in gts:
        cand = [k for k, (p, x, y, s, sc, _B) in enumerate(dets)
                if k not in used and abs(x - gx) <= L / 2 and abs(y - gy) <= L / 2 and L / 2 <= s <= 2 * L]
        if not cand:
            res.append("fehlt"); continue
        k = max(cand, key=lambda k: dets[k][4]); used.add(k)
        res.append("ok" if dets[k][0] == d else "falsch")
    return res, len(dets) - len(used)


def draw(img, dets, gts, path):
    rgb = np.repeat((img * 255).astype(np.uint8)[..., None], 3, axis=2)

    def rect(x0, y0, x1, y1, col, t=2):
        x0, y0 = max(0, int(x0)), max(0, int(y0)); x1, y1 = min(rgb.shape[1] - 1, int(x1)), min(rgb.shape[0] - 1, int(y1))
        rgb[y0:y0 + t, x0:x1] = col; rgb[y1 - t:y1, x0:x1] = col
        rgb[y0:y1, x0:x0 + t] = col; rgb[y0:y1, x1 - t:x1] = col
    for (_d, _x, _y, _L, x0, y0, x1, y1) in gts:
        rect(x0, y0, x1, y1, (0, 120, 255))
    for (p, x, y, s, _sc, _B) in dets:
        rect(x - s / 2, y - s / 2, x + s / 2, y + s / 2, (0, 200, 0), 3)
    hdr = b"P6 %d %d 255\n" % (rgb.shape[1], rgb.shape[0])
    path.write_bytes(hdr + rgb.tobytes())


_JOB = None


def scene_eval(s):
    torch.set_num_threads(1)
    qops, y, p, margins, threshold, check = _JOB
    rng = np.random.default_rng(2_000_000_000 + s)
    img, gts = make_scene(rng, y, p, s % 5)   # 0..4 Ziffern, gleich verteilt
    v, low, b, box, _lab = scene_windows(img, gts, threshold)
    xq = fixed.to_fixed(scale_pixels(v), FRAC)
    logits = q_forward(qops, xq)
    if check and s < 3:
        ref = fixed.golden_forward_ops(qops, xq[:2000], FRAC)
        assert (ref == logits[:2000]).all(), "Q8.8-Rechnung weicht ab"
    rch = [any((window_labels([(d, gx, gy, L)], B, positions(W, B), positions(H, B)) == d).any() for B in search_lib.LEVELS)
           for (d, gx, gy, L, *_bx) in gts]
    per_m = {}
    for m in margins:
        dets = detect(logits, low, b, box, m)
        res, fp = match(dets, gts)
        per_m[m] = (dets, res, fp)
    return gts, (img if s < 12 else None), per_m, rch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--scenes", type=int, default=500)
    ap.add_argument("--margins", default="0,256,640,1024")
    ap.add_argument("--threshold", type=int, default=96)
    ap.add_argument("--png", type=Path, help="die ersten 12 Szenen mit Treffern als PPM hierhin")
    ap.add_argument("--check", action="store_true", help="Q8.8 gegen fixed.golden_forward_ops pruefen")
    ap.add_argument("--distract", action="store_true",
                    help="Szenen mit Buchstaben (EMNIST-Test), Symbolen, Kritzeln (sonst wie bisher ohne)")
    a = ap.parse_args()

    model, cfg = load_model(a.model)
    search_lib.configure(**cfg)
    search_lib.DISTRACT = a.distract            # die Szenen, nicht das Modell
    if a.distract:
        search_lib.set_letters(search_lib.load_letters("test"))
    qops = fixed.quantize_ops(float_ops(model), FRAC)
    y, p = load_csv(DATA_DIR / "mnist_test.csv")
    margins = [int(m) for m in a.margins.split(",")]
    print(f"Variante {cfg or 'Grundvariante'}: {window_count()} Fenster pro Bild, Stufen {search_lib.LEVELS}, "
          f"Schwelle {a.threshold}, {a.scenes} Szenen{' mit Ablenkern' if a.distract else ''}")

    stats = {m: {"res": [], "fp": 0, "fp_empty": 0, "sizes": []} for m in margins}
    n_empty = 0; reach = []; t0 = time.time()
    global _JOB
    _JOB = (qops, y, p, margins, a.threshold, a.check)
    with Pool() as pool:
        for s, (gts, img, per_m, rch) in enumerate(pool.imap(scene_eval, range(a.scenes), chunksize=4)):
            n_empty += len(gts) == 0
            reach += rch
            for m in margins:
                dets, res, fp = per_m[m]
                st = stats[m]; st["res"] += res; st["fp"] += fp; st["fp_empty"] += fp if not gts else 0
                st["sizes"] += [g[3] for g in gts]
                if a.png and m == 640 and s < 12:
                    a.png.mkdir(parents=True, exist_ok=True)
                    draw(img, dets, gts, a.png / f"scene{s:02d}.ppm")
            if s % 100 == 99:
                print(f"  {s + 1} Szenen ({time.time() - t0:.0f} s)", flush=True)

    reach = np.array(reach)
    print(f"\n{len(reach)} Ziffern, davon erreichbar {reach.sum()} ({100 * reach.mean():.1f} %); "
          f"{n_empty} leere Szenen")
    print("Vorsprung | gefunden+richtig (erreichbar) | falsche Ziffer | fehlt | Fehlalarme/Szene | leere Szenen mit Fehlalarm")
    for m in margins:
        st = stats[m]; r = np.array(st["res"])
        ok = (r == "ok"); fa = (r == "falsch"); mi = (r == "fehlt")
        print(f"{m:9d} | {100 * ok.mean():5.1f} % ({100 * ok[reach].mean():5.1f} %) | {100 * fa.mean():5.1f} % | "
              f"{100 * mi.mean():5.1f} % | {st['fp'] / a.scenes:6.2f} | {st['fp_empty']}")
    m = 640 if 640 in margins else margins[0]
    r = np.array(stats[m]["res"]); L = np.array(stats[m]["sizes"])
    print(f"\nnach Ziffergroesse (Vorsprung {m}): Stufe | Hoehe px | gefunden+richtig (erreichbar)")
    for B in search_lib.LEVELS[::-1]:
        sel = (L >= 14 * B) & (L < 28 * B)
        if sel.any():
            print(f"  B={B:2d} | {14 * B:3d}-{28 * B:3d} | {100 * (r[sel] == 'ok').mean():5.1f} % "
                  f"({100 * (r[sel & reach] == 'ok').mean():5.1f} %, n={sel.sum()})")


if __name__ == "__main__":
    main()
