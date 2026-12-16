#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Fenstersuche auf den echten Kamerabildern (search/grabs/real/*.pgm, labels.csv:
NAME;Ziffern;Beschreibung) fuer ein oder mehrere Modelle auswerten.

Ohne Kaesten in labels.csv wird nur nach Ziffernwerten zugeordnet: jede erwartete Ziffer
verbraucht hoechstens einen Treffer mit ihrem Wert (der mit dem groessten Vorsprung);
alle anderen Treffer sind Fehlalarme (auch Doppeltreffer auf derselben Ziffer).

    cd SiliconBrain/pytorch && uv run python search/scripts/eval_real.py \
        search/runs/pad.pt search/runs/dist.pt [--margins 0,640,1280]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_lib  # noqa: E402
from search_lib import scene_windows  # noqa: E402
from train_search import load_model  # noqa: E402
from eval_search import FRAC, detect, q_forward  # noqa: E402
from detect_frames import load_pgm  # noqa: E402

from mnist_mlp import fixed  # noqa: E402
from mnist_mlp.data import scale_pixels  # noqa: E402
from mnist_mlp.train import float_ops  # noqa: E402

REAL = Path(__file__).resolve().parent.parent / "grabs" / "real"


def score(dets, want):
    """-> (richtig, fehlend, Fehlalarme, [Vorsprung der richtigen], [Vorsprung der Fehlalarme])."""
    left = list(want)
    ok_m, fa_m = [], []
    for (d, _x, _y, _s, sc, _b) in sorted(dets, key=lambda t: -t[4]):
        if d in left:
            left.remove(d); ok_m.append(sc)
        else:
            fa_m.append(sc)
    return len(want) - len(left), len(left), len(fa_m), ok_m, fa_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--margins", default="0,640,1280")
    ap.add_argument("--threshold", type=int, default=96)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    margins = [int(m) for m in a.margins.split(",")]
    sheets = []
    for line in (REAL / "labels.csv").read_text().splitlines():
        name, digits, desc = line.split(";", 2)
        sheets.append((name, [int(c) for c in digits], desc))

    for mp in a.models:
        model, cfg = load_model(mp)
        search_lib.configure(**cfg)
        qops = fixed.quantize_ops(float_ops(model), FRAC)
        print(f"\n{mp.name}: Stufen {search_lib.LEVELS}, {search_lib.window_count()} Fenster")
        tot = {m: [0, 0, 0] for m in margins}
        oks, fas = [], []
        for name, want, desc in sheets:
            img = load_pgm(REAL / f"{name}.pgm")
            v, low, b, box, _ = scene_windows(img, None, a.threshold)
            logits = q_forward(qops, fixed.to_fixed(scale_pixels(v), FRAC))
            row = []
            for m in margins:
                ok, miss, fa, okm, fam = score(detect(logits, low, b, box, m), want)
                tot[m][0] += ok; tot[m][1] += miss; tot[m][2] += fa
                row.append(f"{ok}/{len(want)} +{fa}FA")
                if m == 0:
                    oks += okm; fas += fam
            print(f"  {name} {''.join(map(str, want)) or '-':4s} {' | '.join(row):30s} {desc}")
        n = sum(len(w) for _, w, _ in sheets)
        print("  Summe: " + " | ".join(f"Vorsprung {m / 256:.1f}: {t[0]}/{n} richtig, {t[2]} Fehlalarme"
                                         for m, t in tot.items()))
        print(f"  Vorsprung richtige Ziffern: {' '.join(f'{x / 256:.1f}' for x in sorted(oks))}")
        print(f"  Vorsprung Fehlalarme (>2):  {' '.join(f'{x / 256:.1f}' for x in sorted(fas) if x > 512)}")


if __name__ == "__main__":
    main()
