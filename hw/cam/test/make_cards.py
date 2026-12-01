# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Printable test cards for the camera's digit centring.

Each card is a square that the user lines up with the green network window on the
HDMI preview. It holds one MNIST test digit (black ink on white paper), centred, shifted
by a few network pixels, or scaled. The script also predicts what nn_core should answer
for every card, with the camera pipeline modelled as in hw/cam/rtl/cam_nn_feeder.vhd and
sw/src/hal_mock_core.c (perfect alignment, no blur, auto levels):

    s  = mean brightness of the 16x16-pixel block (here: of the card's 28x28 cells)
    v  = 255 * (hi - s) / (hi - lo)                (lo, hi = darkest / brightest cell)
    threshold: v = 0 where v < THRESHOLD           (--threshold, 0 = off)
    scaling (soft-scale, the CPU model of the fabric scaler): the bounding box of v > 0 is scaled so its longer
      side is 20 pixels, area average in integers as sw/include/cam_scale.h
    centring: dx = 14 - round(SX / S), dy likewise (S = sum v, SX = sum x*v, half up), 0 fill
    q  = round(v / 252.45 + 0.01) in Q8.8           (same integer formula as the C mock)

Usage (from the repository root):
    uv run --project pytorch python hw/cam/test/make_cards.py \\
        [--qnet nn/generated/network.qnet] [--csv data/mnist_test.csv] [--out build/cam_cards]
        [--threshold T]

Writes <out>/cards.pdf (A4, 6 cards per page) and <out>/cards.csv (one row per card, read
by cam_hitrate.py).
"""

import argparse
import csv
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "pytorch" / "src"))
from mnist_mlp.data import load_csv  # noqa: E402
from mnist_mlp.fixed import golden_forward  # noqa: E402
from mnist_mlp.qnet2onnx import read_qnet  # noqa: E402

GRID = 28
# (name, dx, dy, scale): shifts in network pixels (+x right, +y down), scale about the centre.
VARIANTS = [
    ("centre", 0, 0, 1.0),
    ("left4", -4, 0, 1.0),
    ("right4", 4, 0, 1.0),
    ("up4", 0, -4, 1.0),
    ("down4", 0, 4, 1.0),
    ("small70", 0, 0, 0.7),
    ("large130", 0, 0, 1.3),
]
PX_PER_CELL = 20  # card raster: 560 x 560 pixels


def render(ink: np.ndarray, dx: float, dy: float, scale: float) -> np.ndarray:
    """MNIST ink (28x28, 0..1) -> card raster ink (560x560, 0..1), bilinear."""
    n = GRID * PX_PER_CELL
    u = (np.arange(n) + 0.5) / PX_PER_CELL  # card coordinate in cells
    src_x = (u - GRID / 2 - dx) / scale + GRID / 2 - 0.5
    src_y = (u - GRID / 2 - dy) / scale + GRID / 2 - 0.5
    padded = np.pad(ink, 1)  # 0 outside the image

    def taps(c):
        c = np.clip(c + 1, 0, GRID)  # index into padded
        i0 = np.floor(c).astype(int)
        i1 = np.minimum(i0 + 1, GRID + 1)
        return i0, i1, c - i0

    y0, y1, fy = taps(src_y)
    x0, x1, fx = taps(src_x)
    top = padded[y0][:, x0] * (1 - fx) + padded[y0][:, x1] * fx
    bot = padded[y1][:, x0] * (1 - fx) + padded[y1][:, x1] * fx
    return top * (1 - fy)[:, None] + bot * fy[:, None]


def _scale_weights(lo: int, w: int, L: int) -> np.ndarray:
    """Integer overlaps (GRID x GRID) of output pixel k with source pixel j, in 1/20 pixel units."""
    k = np.arange(GRID)[:, None]
    j = np.arange(GRID)[None, :]
    s = 20 * lo + 10 * w + (k - 14) * L
    return np.clip(np.minimum(s + L, 20 * j + 20) - np.maximum(s, 20 * j), 0, None).astype(np.int64)


def scale_to_box(v: np.ndarray) -> np.ndarray:
    """MNIST size normalisation of a 28x28 image, bit-exact with cam_scale() in cam_scale.h."""
    ys, xs = np.nonzero(v)
    if len(xs) == 0:
        return np.zeros_like(v)
    x0, y0 = int(xs.min()), int(ys.min())
    w, h = int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1
    L = max(w, h)
    acc = _scale_weights(y0, h, L) @ v.astype(np.int64) @ _scale_weights(x0, w, L).T
    return (acc + L * L // 2) // (L * L)


def camera_inputs(card_ink: np.ndarray, center: bool, threshold: int = 0,
                  scale: bool = False) -> tuple[np.ndarray, int, int]:
    """Card raster ink -> nn_core inputs (Q8.8 ints, 784), as the fabric computes them
    (scale: as CTRL.SCALE / 'nncore cam watch --soft-scale', which also centres)."""
    v, dx, dy = camera_pixels(card_ink, center, threshold, scale)
    return (256 * (10000 * v + 25245) + 1262250) // 2524500, dx, dy


def camera_pixels(card_ink: np.ndarray, center: bool, threshold: int = 0,
                  scale: bool = False) -> tuple[np.ndarray, int, int]:
    """Card raster ink -> the network's 28x28 image (784 ints, 0 = paper .. 255 = ink): what
    the camera block's IMAGE copy holds (and 'nncore cam watch --pixels' prints)."""
    cells = card_ink.reshape(GRID, PX_PER_CELL, GRID, PX_PER_CELL).mean(axis=(1, 3))
    s = 1.0 - cells  # brightness: paper 1, ink 0
    lo, hi = s.min(), s.max()
    v = np.floor(255.0 * (hi - s) / max(hi - lo, 1e-9)).astype(np.int64)
    v[v < threshold] = 0
    if scale:
        v = scale_to_box(v)
        center = True
    dx = dy = 0
    total = int(v.sum())
    if center and total > 0:
        ys, xs = np.mgrid[0:GRID, 0:GRID]
        dx = GRID // 2 - (int((xs * v).sum()) + total // 2) // total
        dy = GRID // 2 - (int((ys * v).sum()) + total // 2) // total
        u = np.zeros_like(v)
        src = v[max(0, -dy):GRID - max(0, dy), max(0, -dx):GRID - max(0, dx)]
        u[max(0, dy):max(0, dy) + src.shape[0], max(0, dx):max(0, dx) + src.shape[1]] = src
        v = u
    return v.reshape(-1), dx, dy


def predict(layers, frac, q):
    out = golden_forward(layers, q[None, :], frac)[0]
    order = np.argsort(-out, kind="stable")
    margin = (out[order[0]] - out[order[1]]) / 2.0**frac
    return int(order[0]), float(margin)


def pick_digits(layers, frac, labels, pixels, per_class_pool=200):
    """Per class: the test image with the largest score margin among the first ones."""
    q_all = np.floor((256 * (10000 * pixels.astype(np.int64) + 25245) + 1262250) / 2524500).astype(np.int64)
    picks = {}
    for d in range(10):
        idx = np.flatnonzero(labels == d)[:per_class_pool]
        out = golden_forward(layers, q_all[idx], frac)
        top2 = np.sort(out, axis=1)[:, -2:]
        ok = out.argmax(axis=1) == d
        margin = np.where(ok, top2[:, 1] - top2[:, 0], -1)
        picks[d] = int(idx[int(np.argmax(margin))])
    return picks


# --- minimal PDF writer (A4, gray images, lines, Helvetica text) ---------------------------

class Pdf:
    def __init__(self):
        self.objs = []

    def add(self, body: bytes) -> int:
        self.objs.append(body)
        return len(self.objs)

    def image(self, gray: np.ndarray) -> int:
        h, w = gray.shape
        data = zlib.compress(gray.astype(np.uint8).tobytes(), 9)
        head = (f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray "
                f"/BitsPerComponent 8 /Filter /FlateDecode /Length {len(data)} >>\nstream\n").encode()
        return self.add(head + data + b"\nendstream")

    def write(self, path: Path, pages: list[tuple[bytes, dict[str, int]]]):
        font = self.add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        pages_id = len(self.objs) + 2 * len(pages) + 1
        kids = []
        for content, images in pages:
            c = self.add(f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream")
            xo = " ".join(f"/{k} {v} 0 R" for k, v in images.items())
            kids.append(self.add(
                (f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 595.28 841.89] /Contents {c} 0 R "
                 f"/Resources << /Font << /F1 {font} 0 R >> /XObject << {xo} >> >> >>").encode()))
        assert self.add(("<< /Type /Pages /Kids [" + " ".join(f"{k} 0 R" for k in kids)
                         + f"] /Count {len(kids)} >>").encode()) == pages_id
        cat = self.add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode())
        out = bytearray(b"%PDF-1.4\n")
        offs = []
        for i, body in enumerate(self.objs, 1):
            offs.append(len(out))
            out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
        xref = len(out)
        out += f"xref\n0 {len(self.objs) + 1}\n0000000000 65535 f \n".encode()
        out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
        out += f"trailer\n<< /Size {len(self.objs) + 1} /Root {cat} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
        path.write_bytes(out)


MM = 72 / 25.4


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--qnet", type=Path, default=ROOT / "nn/generated/network.qnet")
    ap.add_argument("--csv", type=Path, default=ROOT / "data/mnist_test.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "build/cam_cards")
    ap.add_argument("--size-mm", type=float, default=75.0, help="printed square, default 75 mm")
    ap.add_argument("--threshold", type=int, default=0,
                    help="background threshold as set with 'nncore cam threshold' (0..255, default 0 = off)")
    args = ap.parse_args()

    frac, layers = read_qnet(args.qnet)
    labels, pixels = load_csv(args.csv)
    picks = pick_digits(layers, frac, labels, pixels)

    cards = []
    for d in range(10):
        ink = pixels[picks[d]].reshape(GRID, GRID) / 255.0
        for name, dx, dy, sc in VARIANTS:
            card = render(ink, dx, dy, sc)
            row = {"card": len(cards) + 1, "label": d, "mnist_index": picks[d], "variant": name,
                   "dx": dx, "dy": dy, "scale": sc}
            for mode, center, sc in (("off", False, False), ("on", True, False), ("soft", True, True)):
                q, sdx, sdy = camera_inputs(card, center, args.threshold, sc)
                pred, margin = predict(layers, frac, q)
                row[f"pred_{mode}"] = pred
                row[f"margin_{mode}"] = round(margin, 2)
                if mode == "on":
                    row["shift_on"] = f"{sdx:+d},{sdy:+d}"
            row["_raster"] = card
            cards.append(row)

    args.out.mkdir(parents=True, exist_ok=True)
    pdf, pages = Pdf(), []
    side = args.size_mm * MM
    cols, rows = 2, 3
    gap_x = (595.28 - cols * side) / (cols + 1)
    gap_y = (841.89 - rows * side) / (rows + 1)
    for p in range(0, len(cards), cols * rows):
        content, images = [], {}
        for k, row in enumerate(cards[p:p + cols * rows]):
            x = gap_x + (k % cols) * (side + gap_x)
            y = 841.89 - (k // cols + 1) * (side + gap_y)
            name = f"Im{k}"
            images[name] = pdf.image(np.round(255 * (1 - row["_raster"])))
            content.append(f"q {side:.2f} 0 0 {side:.2f} {x:.2f} {y:.2f} cm /{name} Do Q")
            # corner marks just outside the square (the window sees only the inside)
            m, L = 2.5 * MM, 6 * MM
            content.append("0.5 w 0 G")
            for cx, cy, sx, sy in ((x, y, -1, -1), (x + side, y, 1, -1), (x, y + side, -1, 1), (x + side, y + side, 1, 1)):
                ox, oy = cx + sx * m, cy + sy * m
                content.append(f"{ox:.2f} {oy:.2f} m {ox - sx * L:.2f} {oy:.2f} l S")
                content.append(f"{ox:.2f} {oy:.2f} m {ox:.2f} {oy - sy * L:.2f} l S")
            label = f"card {row['card']}: digit {row['label']}, {row['variant']}"
            content.append(f"BT /F1 9 Tf {x:.2f} {y - 5.5 * MM:.2f} Td ({label}) Tj ET")
        pages.append(("\n".join(content).encode(), images))
    pdf.write(args.out / "cards.pdf", pages)

    fields = [k for k in cards[0] if not k.startswith("_")]
    with open(args.out / "cards.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in cards:
            w.writerow({k: row[k] for k in fields})

    print(f"{len(cards)} cards, {len(pages)} pages -> {args.out / 'cards.pdf'}, {args.out / 'cards.csv'}")
    print(f"MNIST test images used: {', '.join(f'{d}:#{picks[d]}' for d in range(10))}")
    print(f"Digital baseline (perfect alignment, threshold {args.threshold}), "
          "correct cards per variant, centring off / on / scaled:")
    for name, *_ in VARIANTS:
        sel = [c for c in cards if c["variant"] == name]
        n = [sum(c[f"pred_{m}"] == c["label"] for c in sel) for m in ("off", "on", "soft")]
        print(f"  {name:9s} {n[0]:2d}/10  {n[1]:2d}/10  {n[2]:2d}/10")


if __name__ == "__main__":
    main()
