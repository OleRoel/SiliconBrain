#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Ganzzahliges Modell der Fenstersuche, wie sie in die Hardware soll (Referenz fuer RTL und
Testbench). Eingabe: die 320 x 240 Quads der Vorschau, q = (R + G + G + B) / 16 (10 bit), wie
'nncore cam grab' sie liefert.

Stufen (Blockgroesse B in Kamerapixeln, ein Block = (B/2)^2 Quads), Mittelwerte in 10 bit:
    B = 2: q;  4: sum >> 2;  8: sum >> 4;  16: sum >> 6;  24: (sum * 455) >> 16  (~ / 144)
B = 24 hat 26 x 20 Bloecke (die rechten 16 px fallen weg).

Fenster: 28 x 28 Bloecke an den Positionen von search_lib.positions (Schritte STRIDE, bis PAD = 7
Bloecke ueber den Rand). Pro Fenster:
    lo, hi = min / max der Bloecke im Bild (aussen zaehlt nicht)
    low    = hi - lo < MIN_CONTRAST (256 von 1023 = 1024 von 4095): uebersprungen, ebenso wenn
             2 (hi - lo_c) < hi - lo mit lo_c = min der mittleren 16 x 16 Bloecke im Bild (die Mitte
             hat keine Tinte; keine Mitte im Bild: uebersprungen). Kostet auf echten Blaettern und
             Szenen keinen Treffer und spart gut 30 % der Netzlaeufe.
    r      = max(hi - lo, MIN_RANGE = 16)
    m      = floor(255 * 2^16 / r)                  (eine Division pro Fenster)
    d      = min(hi - x, r) im Bild, 0 aussen (Papier)
    v      = (d * m) >> 16, 0 wenn v < THRESHOLD    (0 .. 255)
    in     = NORM[v] = floor((2^8 (10000 v + 25245) + 1262250) / 2524500)  (Q8.8, wie der Feeder)
Netz: Q8.8 bit-genau (eval_search.q_forward = fixfold), 11 Ausgaenge, 10 = Hintergrund.
Kandidat: argmax != 10 und Vorsprung (bester - zweitbester Score, gleiche: 0) >= MIN_MARGIN.
Zusammenfassen online, in Suchreihenfolge (Stufen wie LEVELS, Fenster zeilenweise):
    Kasten = Fenstermitte, Groesse 20 B. Konflikt mit einem Eintrag der Liste, wenn
    2 |dx| < max(Groessen) und 2 |dy| < max(Groessen). Hat ein Konfliktpartner einen Vorsprung
    >= dem neuen, oder ist er groesser (fruehere Stufe) mit mindestens dem halben Vorsprung des
    neuen (2 * seiner >= neuer: der neue ist wohl ein Teil der grossen Ziffer), faellt der neue weg; sonst ersetzt er alle Konfliktpartner. Liste voll (MAX_DETS):
    der neue ersetzt den schwaechsten Eintrag, wenn er staerker ist.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_lib  # noqa: E402
from search_lib import GRID  # noqa: E402

import os
QW, QH = 320, 240
MIN_CONTRAST = 256
# Mitten-Tinte: auch uebersprungen, wenn 8 (hi - min der mittleren (2 CENTER_H)^2 Bloecke im Bild)
# < CENTER_F (hi - lo), d. h. die Mitte hat keine Tinte (CENTER_H = 0: aus)
CENTER_H = int(os.environ.get("CENTER_H", "8"))
CENTER_F = int(os.environ.get("CENTER_F", "4"))
MIN_RANGE = 16
MAX_DETS = 48
import os
PREFER_LARGE = os.environ.get("PREFER_LARGE", "1") == "1"  # Konflikt: groesserer Kasten bevorzugt (LARGE_MODE)
NORM = np.array([(256 * (10000 * v + 25245) + 1262250) // 2524500 for v in range(256)], np.int64)


def quads_from_image(img):
    """Szene (640 x 480, Helligkeit 0..1 = 12-bit-Wert / 4095) -> Quads wie die Hardware:
    floor(4 Samples / 16), Samples = round(img * 4095)."""
    s = np.round(np.clip(img, 0, 1) * 4095).astype(np.int64)
    return s.reshape(QH, 2, QW, 2).sum(axis=(1, 3)) >> 4


def level(q, B):
    """Blockmittel der Stufe B (int64), Form (H/B, W/B)."""
    k = B // 2
    ny, nx = QH // k, QW // k
    s = q[: ny * k, : nx * k].reshape(ny, k, nx, k).sum(axis=(1, 3))
    if B == 24:
        return (s * 455) >> 16
    return s >> (2 * (k.bit_length() - 1))


def level_windows(q, B):
    """-> (Fenster [N, 28, 28] int64 mit -1 = aussen, Kaesten [N, 4] px) in Suchreihenfolge."""
    blk = level(q, B)
    P = search_lib.PAD
    pad = np.pad(blk, P, constant_values=-1)
    xs, ys = search_lib.positions(search_lib.W, B), search_lib.positions(search_lib.H, B)
    v = np.lib.stride_tricks.sliding_window_view(pad, (GRID, GRID))[ys + P][:, xs + P]
    X, Y = np.meshgrid(xs * B, ys * B)
    s = GRID * B
    box = np.stack([X, Y, X + s, Y + s], -1).reshape(-1, 4)
    return v.reshape(-1, GRID, GRID), box


def preprocess(win, threshold=96):
    """-> (Q8.8-Eingaben [N, 784] int64, low [N])."""
    inside = win >= 0
    big = np.iinfo(np.int64).max
    lo = np.where(inside, win, big).min(axis=(1, 2))
    hi = win.max(axis=(1, 2))
    low = (hi - lo) < MIN_CONTRAST
    if CENTER_H:
        h = CENTER_H
        c = win[:, GRID // 2 - h:GRID // 2 + h, GRID // 2 - h:GRID // 2 + h]
        mc = np.where(c >= 0, c, big).min(axis=(1, 2))     # big: keine Mitte im Bild
        low = low | (8 * (hi - mc) < CENTER_F * (hi - lo))
    r = np.maximum(hi - lo, MIN_RANGE)
    m = (255 << 16) // r
    d = np.where(inside, np.minimum(hi[:, None, None] - win, r[:, None, None]), 0)
    v = (d * m[:, None, None]) >> 16
    v = np.where(v < threshold, 0, v)
    return NORM[v.reshape(len(win), -1)], low


def candidates(logits, low, box, B, margin):
    """Kandidaten in Suchreihenfolge: (Ziffer, cx, cy, Groesse, Vorsprung, B)."""
    order = np.argsort(-logits, axis=1, kind="stable")
    top = logits[np.arange(len(logits)), order[:, 0]]
    sec = logits[np.arange(len(logits)), order[:, 1]]
    pred, score = order[:, 0], top - sec
    keep = (pred != 10) & ~low & (score >= margin)
    out = []
    for i in np.nonzero(keep)[0]:
        x0, y0, x1, y1 = box[i]
        out.append((int(pred[i]), (x0 + x1) // 2, (y0 + y1) // 2, 20 * B, int(score[i]), B))
    return out


LARGE_MODE = os.environ.get("LARGE_MODE", "half")  # all | contain | half (Hardware: half)


def _large_wins(e, c):
    """Listed entry e (from an earlier, larger level) against the new candidate c."""
    if e[3] <= c[3]:
        return False
    if LARGE_MODE == "contain":      # c lies completely inside e
        return 2 * abs(c[1] - e[1]) + c[3] <= e[3] and 2 * abs(c[2] - e[2]) + c[3] <= e[3]
    if LARGE_MODE == "half":         # e's margin at least half of c's
        return 2 * e[4] >= c[4]
    return True


def merge_online(cands, max_dets=MAX_DETS):
    """Wie cam_search (C_MERGE / C_MERGE2): feste Plaetze, ein neuer kommt in den ersten Platz,
    der frei ist oder einem Konfliktpartner gehoert; volle Liste: der schwaechste (erster bei
    Gleichstand) faellt, wenn der neue staerker ist. Ergebnis in Platzreihenfolge."""
    slots = [None] * max_dets
    for c in cands:
        conf = [j for j, e in enumerate(slots) if e is not None
                and 2 * abs(c[1] - e[1]) < max(c[3], e[3]) and 2 * abs(c[2] - e[2]) < max(c[3], e[3])]
        if any(slots[j][4] >= c[4] or (PREFER_LARGE and _large_wins(slots[j], c)) for j in conf):
            continue
        free = [j for j in range(max_dets) if slots[j] is None or j in conf]
        for j in conf:
            slots[j] = None
        if free:
            slots[free[0]] = c
        else:
            w = min(range(max_dets), key=lambda j: slots[j][4])
            if slots[w][4] < c[4]:
                slots[w] = c
    return [e for e in slots if e is not None]


def search(q, qops, q_forward, margin=640, threshold=96, stats=None, trace=None):
    """Ganze Suche auf den Quads -> Treffer (Ziffer, cx, cy, Groesse, Vorsprung, B).
    trace (Liste): bekommt (argmax, Vorsprung) jedes gerechneten Fensters in Reihenfolge."""
    cands = []
    for B in search_lib.LEVELS:
        win, box = level_windows(q, B)
        x, low = preprocess(win, threshold)
        logits = np.zeros((len(x), 11), np.int64)
        if (~low).any():
            logits[~low] = q_forward(x[~low])
        if stats is not None:
            stats["windows"] = stats.get("windows", 0) + len(x)
            stats["run"] = stats.get("run", 0) + int((~low).sum())
        if trace is not None:
            run = logits[~low]
            o = np.argsort(-run, axis=1, kind="stable")
            r = np.arange(len(run))
            trace += list(zip(o[:, 0].tolist(), (run[r, o[:, 0]] - run[r, o[:, 1]]).tolist()))
        cands += candidates(logits, low, box, B, margin)
    return merge_online(cands)


def main():
    """Erwartete Werte fuer den Testbench (hw/cam/tb/cam_search_tb.vhd):
    hw_model.py MODEL.pt QUADS.pgm OUTDIR [--margin 384] [--threshold 96]
    -> quads.txt (76800 Zeilen), levels.txt (Stufe Adresse Wert), trace.txt (argmax Vorsprung),
       dets.txt (Ziffer Stufe cx cy Vorsprung, in Platzreihenfolge)"""
    import argparse
    from eval_search import FRAC, q_forward
    from train_search import hw_net, load_model
    from mnist_mlp import fixed
    from mnist_mlp.train import float_ops
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("pgm", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--margin", type=int, default=384)
    ap.add_argument("--threshold", type=int, default=96)
    a = ap.parse_args()
    model, cfg = load_model(a.model)
    search_lib.configure(**cfg)
    qops = fixed.quantize_ops(float_ops(hw_net(model)), FRAC)
    d = a.pgm.read_bytes()
    q = np.frombuffer(d, ">u2", offset=len(d) - 2 * QW * QH).reshape(QH, QW).astype(np.int64)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "quads.txt").write_text("".join(f"{v}\n" for v in q.ravel()))
    with open(a.out / "levels.txt", "w") as f:
        for li, B in enumerate((24, 16, 8, 4, 2)):
            for k, v in enumerate(level(q, B).ravel()):
                f.write(f"{li} {k} {v}\n")
    trace = []
    dets = search(q, qops, lambda x: q_forward(qops, x), margin=a.margin, threshold=a.threshold,
                  trace=trace)
    (a.out / "trace.txt").write_text("".join(f"{t} {m}\n" for t, m in trace))
    lv = {24: 0, 16: 1, 8: 2, 4: 3, 2: 4}
    (a.out / "dets.txt").write_text("".join(f"{dg} {lv[B]} {cx} {cy} {sc}\n"
                                            for dg, cx, cy, _s, sc, B in dets))
    print(f"{len(trace)} Fenster gerechnet, {len(dets)} Treffer: {dets}")


if __name__ == "__main__":
    main()
