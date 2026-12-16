#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Ganzzahliges Hardware-Modell (hw_model.py) gegen die Gleitkomma-Suche: echte Blaetter
(grabs/real) und kuenstliche Szenen (mit/ohne Ablenker), gleiche Zuordnung wie eval_real /
eval_search.

    cd SiliconBrain/pytorch && uv run python search/scripts/hw_eval.py search/runs/dist.pt \
        [--scenes 300] [--margins 0,384,640]
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hw_model  # noqa: E402
import search_lib  # noqa: E402
from train_search import hw_net, load_model  # noqa: E402
from eval_search import FRAC, detect, match, q_forward  # noqa: E402
from eval_real import REAL, score  # noqa: E402

from mnist_mlp import fixed  # noqa: E402
from mnist_mlp.data import DATA_DIR, load_csv, scale_pixels  # noqa: E402
from mnist_mlp.train import float_ops  # noqa: E402

_JOB = None


def real_quads(name):
    d = (REAL / f"{name}.pgm").read_bytes()
    return np.frombuffer(d, ">u2", offset=len(d) - 2 * hw_model.QW * hw_model.QH).reshape(
        hw_model.QH, hw_model.QW).astype(np.int64)


def scene_job(s):
    torch.set_num_threads(1)
    qops, y, p, margins, distract, rows, letter_rows, more = _JOB
    search_lib.DISTRACT = distract
    search_lib.LETTER_ROWS = letter_rows
    search_lib.MORE_LETTERS = more
    rng = np.random.default_rng(2_000_000_000 + s)
    img, gts = search_lib.make_scene(rng, y, p, s % 5, rows=rows)
    q = hw_model.quads_from_image(img)
    out = {}
    stats = {}
    for m in margins:
        dets = hw_model.search(q, qops, lambda x: q_forward(qops, x), margin=m,
                               stats=stats if m == margins[0] else None)
        dets = [(d, float(x), float(y_), float(sz), sc, b) for (d, x, y_, sz, sc, b) in dets]
        out[m] = match(dets, gts)
    return gts, out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--scenes", type=int, default=300)
    ap.add_argument("--margins", default="0,384,640")
    ap.add_argument("--rows", action="store_true", help="auch Szenen mit dicht stehenden Ziffernreihen")
    ap.add_argument("--letters", action="store_true",
                    help="auch Szenen mit vielen Buchstaben und Reihen mit Buchstaben")
    ap.add_argument("--stride", default="",
                    help="Schritte der Suche abweichend vom Training, z. B. 2:4,4:3 (Stufe B:Bloecke)")
    a = ap.parse_args()
    margins = [int(m) for m in a.margins.split(",")]
    model, cfg = load_model(a.model)
    if a.stride:
        cfg = {**cfg, "stride": {**dict(cfg.get("stride") or {}),
                                 **{int(k): int(v) for k, v in (t.split(":") for t in a.stride.split(","))}}}
    search_lib.configure(**cfg)
    print(f"Schritte {search_lib.STRIDE}")
    qops = fixed.quantize_ops(float_ops(hw_net(model)), FRAC)

    # NORM == to_fixed(scale_pixels(v)): die Normierung der Hardware ist die des Trainings
    v = np.arange(256)
    assert (hw_model.NORM == fixed.to_fixed(scale_pixels(v[None, :]), FRAC)[0]).all(), "NORM weicht ab"

    print(f"{a.model.name}: Stufen {search_lib.LEVELS}, {search_lib.window_count()} Fenster")
    print("\nEchte Blaetter: Hardware-Modell (Gleitkomma-Suche)")
    sheets = [ln.split(";", 2) for ln in (REAL / "labels.csv").read_text().splitlines()]
    from detect_frames import load_pgm
    tot = {m: [0, 0, 0, 0] for m in margins}
    n = 0
    for name, digits, desc in sheets:
        want = [int(c) for c in digits]; n += len(want)
        q = real_quads(name)
        st = {}
        row = []
        img = load_pgm(REAL / f"{name}.pgm")
        vf, lowf, bf, boxf, _ = search_lib.scene_windows(img, None)
        logf = q_forward(qops, fixed.to_fixed(scale_pixels(vf), FRAC))
        for m in margins:
            ok, _mi, fa, _a, _b = score(hw_model.search(q, qops, lambda x: q_forward(qops, x), margin=m,
                                                        stats=st if m == margins[0] else None), want)
            okf, _mf, faf, _c, _d = score(detect(logf, lowf, bf, boxf, m), want)
            tot[m][0] += ok; tot[m][1] += fa; tot[m][2] += okf; tot[m][3] += faf
            row.append(f"{ok}/{len(want)} +{fa} ({okf}/{len(want)} +{faf})")
        print(f"  {name} {digits or '-':4s} {' | '.join(row)}  [{st['run']}/{st['windows']} Fenster gerechnet]  {desc}")
    for m in margins:
        t = tot[m]
        print(f"  Vorsprung {m / 256:.1f}: {t[0]}/{n} richtig, {t[1]} Fehlalarme  (Gleitkomma {t[2]}/{n}, {t[3]})")

    y, p = load_csv(DATA_DIR / "mnist_test.csv")
    global _JOB
    kinds = [("ohne Ablenker", False, False, 0.0, False), ("mit Ablenker", True, False, 0.0, False)]
    if a.rows:
        kinds.append(("Ziffernreihen", False, True, 0.0, False))
    if a.letters:
        kinds += [("mit vielen Buchstaben", True, False, 0.0, True),
                  ("Reihen mit Buchstaben", True, True, 0.5, False)]
    search_lib.set_letters(search_lib.load_letters("test"))
    for kind, distract, rows, letter_rows, more in kinds:
        _JOB = (qops, y, p, margins, distract, rows, letter_rows, more)
        t0 = time.time()
        with Pool() as pool:
            res = pool.map(scene_job, range(a.scenes), chunksize=4)
        run = sum(r[2]["run"] for r in res); win = sum(r[2]["windows"] for r in res)
        print(f"\n{a.scenes} Szenen {kind} ({time.time() - t0:.0f} s), "
              f"gerechnete Fenster {run / a.scenes:.0f} von {win / a.scenes:.0f} pro Szene:")
        for m in margins:
            r = np.concatenate([np.array(x[1][m][0]) for x in res if x[1][m][0]])
            fp = sum(x[1][m][1] for x in res)
            print(f"  Vorsprung {m / 256:.1f}: gefunden+richtig {100 * (r == 'ok').mean():.1f} %, "
                  f"falsch {100 * (r == 'falsch').mean():.1f} %, Fehlalarme/Szene {fp / a.scenes:.2f}")


if __name__ == "__main__":
    main()
