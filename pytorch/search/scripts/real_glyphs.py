# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Echte Ziffern aus Aufnahmen eines beschrifteten Blatts als MNIST-artige 28 x 28-Bilder:
real_glyphs.py OUT.npz LABEL GRAB.pgm ...  (LABEL = Ziffern in Lesereihenfolge; nur Aufnahmen,
in denen seg_grab genau len(LABEL) Ziffern findet). Laeuft mit System-python3 (PIL)."""
import sys
import numpy as np
from PIL import Image
from seg_grab import quads, segment

def glyph(q, b):
    k = 16
    t = q.reshape(240 // k, k, 320 // k, k).max(axis=(1, 3))
    bg = np.kron(t, np.ones((k, k)))
    x0, y0, x1, y1 = (v // 2 for v in b)
    c = (bg[y0:y1, x0:x1] - q[y0:y1, x0:x1]) / bg[y0:y1, x0:x1]       # Tinte 0..~0.6
    c = np.clip((c - 0.12) / max(c.max() - 0.12, 1e-3), 0, 1)
    h, w = c.shape
    s = 20 / max(h, w)
    im = Image.fromarray((c * 255).astype(np.uint8)).resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    a = np.asarray(im, np.float32)
    out = np.zeros((28, 28), np.float32)
    ys, xs = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    cy, cx = (a * ys).sum() / a.sum(), (a * xs).sum() / a.sum()      # Schwerpunkt wie MNIST auf 14, 14
    oy, ox = int(round(14 - cy)), int(round(14 - cx))
    oy, ox = min(max(oy, 0), 28 - a.shape[0]), min(max(ox, 0), 28 - a.shape[1])
    out[oy:oy + a.shape[0], ox:ox + a.shape[1]] = a
    return out.astype(np.uint8)

out, label, grabs = sys.argv[1], sys.argv[2], sys.argv[3:]
X, Y = [], []
for g in grabs:
    bs = segment(g)
    if len(bs) != len(label):
        print(f"{g}: {len(bs)} statt {len(label)} Ziffern, uebersprungen"); continue
    q = quads(g)
    X += [glyph(q, b) for b in bs]; Y += [int(c) for c in label]
np.savez(out, x=np.array(X).reshape(len(X), 784), y=np.array(Y))
print(f"{len(Y)} Ziffern aus {len(Y) // len(label)} Aufnahmen -> {out}")
