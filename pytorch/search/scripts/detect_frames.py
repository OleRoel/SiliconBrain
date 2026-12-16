#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Fenstersuche auf echten Kamerabildern ('nncore cam grab f.pgm' auf dem Board): 320x240
Bayer-Quads (R+G+G+B)/16, 10 bit. Jedes Quad wird zu 2x2 Pixeln eines 640x480-Bildes mit
Helligkeit Wert/1023 (also der mittlere 12-bit-Wert / 4095, wie die Blocksummen des Feeders);
die Blockmittel der Stufen sind damit dieselben wie aus den Quads.

Ausgabe pro Bild: die Treffer (Ziffer, Mitte, Groesse, Vorsprung, Stufe) und ein PPM mit
gruenen Kaesten in --out.

    cd SiliconBrain/pytorch && uv run python search/scripts/detect_frames.py \
        search/runs/pad.pt grabs/*.pgm [--margin 640] [--out search/frames]
"""
import argparse
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_lib  # noqa: E402
from search_lib import H, W, scene_windows, window_count  # noqa: E402
from train_search import load_model  # noqa: E402
from eval_search import FRAC, detect, draw, q_forward  # noqa: E402

from mnist_mlp import fixed  # noqa: E402
from mnist_mlp.data import scale_pixels  # noqa: E402
from mnist_mlp.train import float_ops  # noqa: E402


def load_pgm(path: Path) -> np.ndarray:
    """16-bit PGM von 'nncore cam grab' -> 640x480 Helligkeit 0..1."""
    data = path.read_bytes()
    parts, pos = [], 0
    while len(parts) < 4:                      # P5, Breite, Hoehe, Maxval
        while data[pos:pos + 1].isspace():
            pos += 1
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        parts.append(data[pos:end]); pos = end
    pos += 1
    w, h, mx = int(parts[1]), int(parts[2]), int(parts[3])
    if parts[0] != b"P5" or (w, h) != (W // 2, H // 2):
        raise ValueError(f"{path}: {parts[0]!r} {w}x{h}, erwartet P5 {W // 2}x{H // 2}")
    dt = ">u2" if mx > 255 else "u1"
    q = np.frombuffer(data, dtype=dt, count=w * h, offset=pos).reshape(h, w).astype(np.float32)
    return np.repeat(np.repeat(q / 1023.0, 2, axis=0), 2, axis=1)


def ppm_to_png(ppm: Path) -> Path:
    d = ppm.read_bytes()
    w, h = map(int, d.split(b"\n", 1)[0].split()[1:3])
    px = d[len(d) - w * h * 3:]
    raw = b"".join(b"\x00" + px[y * w * 3:(y + 1) * w * 3] for y in range(h))

    def ch(t, b):
        return struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b) & 0xFFFFFFFF)
    png = ppm.with_suffix(".png")
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                    + ch(b"IDAT", zlib.compress(raw, 9)) + ch(b"IEND", b""))
    ppm.unlink()
    return png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("frames", type=Path, nargs="+")
    ap.add_argument("--margin", type=int, default=640)
    ap.add_argument("--threshold", type=int, default=96)
    ap.add_argument("--out", type=Path, default=Path("search/frames"))
    ap.add_argument("--png", action="store_true", help="PNG statt PPM schreiben")
    a = ap.parse_args()

    model, cfg = load_model(a.model)
    search_lib.configure(**cfg)
    qops = fixed.quantize_ops(float_ops(model), FRAC)
    print(f"{a.model.name}: {window_count()} Fenster pro Bild, Vorsprung >= {a.margin}, Schwelle {a.threshold}")
    a.out.mkdir(parents=True, exist_ok=True)
    for f in a.frames:
        img = load_pgm(f)
        v, low, b, box, _lab = scene_windows(img, None, a.threshold)
        logits = q_forward(qops, fixed.to_fixed(scale_pixels(v), FRAC))
        dets = detect(logits, low, b, box, a.margin)
        txt = ", ".join(f"{d} bei ({x:.0f},{y:.0f}) {s:.0f}px +{sc / 256:.1f} B{bb}"
                        for (d, x, y, s, sc, bb) in dets) or "nichts"
        print(f"{f.name}: Helligkeit {img.min():.2f}..{img.max():.2f}, {len(dets)} Treffer: {txt}")
        draw(img, dets, [], a.out / (f.stem + ".ppm"))
        if a.png:
            ppm_to_png(a.out / (f.stem + ".ppm"))


if __name__ == "__main__":
    main()
