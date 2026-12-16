# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Ziffernsuche im ganzen Kamerabild, Weg A (PC-Test): gemeinsame Teile.

Szenen: 640 x 480 Helligkeitsbilder (Papier 1 .. Tinte 0) mit 0..4 MNIST-Ziffern beliebiger
Groesse und Lage, Vignettierung, Verlauf, Rauschen, manchmal Schatten und Papierkante.

Fensterpyramide wie in der Hardware geplant: Blocksummen (hier Mittelwerte) mit Blockgroesse
B = 16, 8, 4, 2 ueber das ganze Bild, Fenster 28 x 28 Bloecke, Schritt 4 Bloecke (1 bei B = 16). Pro Fenster
nur das, was der Feeder billig kann: Streckung auf das eigene Min/Max (mit MIN_RANGE), Schwelle,
Kontrastpruefung. Kein Skalieren / Zentrieren (zu langsam fuer ~5000 Fenster pro Bild); das
uebernimmt die Pyramide, das Netz lernt die Restverschiebung von +-2 Bloecken.

Fensterlabel: Ziffer d, wenn eine Ziffer (laengere Seite L ihres Tintenkastens) mit
14 B <= L < 28 B und Mitte hoechstens einen halben Schritt neben der Fenstermitte liegt (dann trifft jede Ziffer
von 28 bis 448 px auf genau einer Stufe mindestens ein Fenster); -1 (egal) im Grenzbereich
12..32 B / halber Schritt + 1 B; sonst 10 = Hintergrund.
configure(): Fenster ueber den Rand (pad), Zentrieren pro Fenster (center), Schritt pro Stufe.
"""
import numpy as np

W, H = 640, 480
GRID = 28
LEVELS = (16, 8, 4, 2)
STRIDE = {24: 2, 16: 1, 8: 4, 4: 4, 2: 4}   # Bloecke; auf der groessten Stufe passen sonst kaum Fenster ins Bild
PAD = 0               # Bloecke, die ein Fenster ueber den Bildrand ragen darf (aussen = Papier)
CENTER = False        # pro Fenster Schwerpunkt auf (14, 14) schieben, wie Feeder-Schritt 2b


def configure(pad=False, center=False, stride=None, levels=None, distract=False):
    """Variante waehlen. pad: Fenster bis 7 Bloecke ueber den Rand (eine Ziffer der Stufe ist
    mindestens 14 B hoch, ihre Mitte also >= 7 B vom Rand), aussen Papier. levels: Blockgroessen
    (z. B. (24, 16, 8, 4, 2): B = 24 fuer Ziffern ueber ~320 px). distract: Buchstaben, Symbole
    und Kritzel als Hintergrund in den Szenen (nur Training/Auswertung, nicht die Suche)."""
    global PAD, CENTER, STRIDE, LEVELS, DISTRACT
    PAD = 7 if pad else 0
    CENTER = center
    if stride:
        STRIDE = {**STRIDE, **{int(k): int(v) for k, v in dict(stride).items()}}
    if levels:
        LEVELS = tuple(int(b) for b in levels)
    DISTRACT = distract


DISTRACT = False
N_HARD = 10           # Training: harte Negative pro Szene
N_PART = 0            # Training: Ausschnitte zu grosser Ziffern (L >= 32 B) pro Szene
LMAX = 420.0          # Training: groesste Ziffer
ROWS = 0.0            # Training: Anteil der Szenen mit dicht stehenden Ziffernreihen
LETTER_ROWS = 0.0     # Anteil der Reihen mit Buchstaben (halb gemischt, halb nur Buchstaben = Woerter)
MORE_LETTERS = False  # mehr Ablenker pro Szene, vor allem Buchstaben
import os as _os
EURO = float(_os.environ.get("SEARCH_EURO", "0"))  # Anteil der 1en mit Aufstrich / 7en mit Querstrich


def _seg(canvas, a, b, r):
    """Weicher Strich von a nach b (x, y) auf einem 28 x 28-Bild (0..1)."""
    a, b = np.clip(np.asarray(a, np.float32), 1, GRID - 2), np.clip(np.asarray(b, np.float32), 1, GRID - 2)
    yy, xx = np.mgrid[0:GRID, 0:GRID].astype(np.float32)
    d = b - a
    t = np.clip(((xx - a[0]) * d[0] + (yy - a[1]) * d[1]) / max(float(d @ d), 1e-6), 0, 1)
    dist = np.hypot(xx - a[0] - t * d[0], yy - a[1] - t * d[1])
    np.maximum(canvas, np.clip(r + 0.5 - dist, 0, 1), out=canvas)


REAL_X = None        # echte Ziffern (N x 784, uint8), z. B. data/real17.npz
REAL_Y = None
REAL_P = 0.0         # Anteil der Ziffern, die aus REAL_X kommen (leicht gedreht / geschert)


def set_real(path, p):
    global REAL_X, REAL_Y, REAL_P
    d = np.load(path)
    REAL_X, REAL_Y, REAL_P = d["x"], d["y"], p


def _affine(rng, img):
    """Zufaellige kleine Drehung (+-12 Grad), Scherung (+-0.2) und Streckung um die Bildmitte, bilinear."""
    a = np.deg2rad(rng.uniform(-12, 12)); sh = rng.uniform(-0.2, 0.2)
    sx, sy = rng.uniform(0.85, 1.1), rng.uniform(0.85, 1.1)
    M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array([[sx, sh], [0, sy]])
    Mi = np.linalg.inv(M)
    yy, xx = np.mgrid[0:GRID, 0:GRID].astype(np.float32) - 13.5
    u = Mi[0, 0] * xx + Mi[0, 1] * yy + 13.5
    v = Mi[1, 0] * xx + Mi[1, 1] * yy + 13.5
    p = np.pad(img.astype(np.float32), 1)
    u, v = np.clip(u + 1, 0, GRID), np.clip(v + 1, 0, GRID)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - u0, v - v0
    u1, v1 = np.minimum(u0 + 1, GRID + 1), np.minimum(v0 + 1, GRID + 1)
    o = (p[v0, u0] * (1 - fu) + p[v0, u1] * fu) * (1 - fv) + (p[v1, u0] * (1 - fu) + p[v1, u1] * fu) * fv
    return np.round(o).astype(np.uint8)


def pick_digit(rng, labels, pixels):
    """-> (Ziffer, 28 x 28-Bild): meist MNIST (ggf. europaeisch), mit REAL_P eine echte Ziffer."""
    if REAL_X is not None and rng.random() < REAL_P:
        k = rng.integers(len(REAL_Y))
        img = _affine(rng, REAL_X[k].reshape(GRID, GRID))
        if (img > 25).sum() >= 5:
            return int(REAL_Y[k]), img
    i = rng.integers(len(labels))
    return int(labels[i]), euro_digit(rng, pixels[i].reshape(GRID, GRID), int(labels[i]))


def euro_digit(rng, img, d):
    """Europaeische Schreibweise mit Wahrscheinlichkeit EURO: 1 mit Aufstrich (Fahne oben nach
    links unten), 7 mit Querstrich durch den Stamm. img: MNIST 28 x 28 (0..255)."""
    if EURO <= 0 or d not in (1, 7) or rng.random() >= EURO:
        return img
    m = img > 100
    ys, xs = np.nonzero(m)
    if len(ys) < 10:
        return img
    top, bot = ys.min(), ys.max()
    h = bot - top + 1
    rowc = m[top + h // 2: bot + 1].sum(axis=1)
    r = float(np.clip(np.median(rowc[rowc > 0]) / 2 if (rowc > 0).any() else 1.5, 0.8, 2.5))
    c = img.astype(np.float32) / 255.0
    bx = xs[ys >= bot - 1].mean()
    if d == 1:
        tx = xs[ys <= top + 1].mean()
        u = np.array([bx - tx, bot - top], np.float32); u /= np.hypot(*u)    # nach unten
        th = np.deg2rad(rng.uniform(25, 48))
        f = np.array([u[0] * np.cos(th) - u[1] * np.sin(th), u[0] * np.sin(th) + u[1] * np.cos(th)])
        _seg(c, (tx, top + 0.5), (tx, top + 0.5) + f * rng.uniform(0.2, 0.42) * h, r)
    else:
        tops = ys <= top + max(2, h // 5)
        cx0, cy0 = xs[tops].max(), top + 0.5                                   # Ecke oben rechts
        k = rng.uniform(0.45, 0.62)
        mx, my = cx0 + k * (bx - cx0), cy0 + k * (bot - cy0)
        half = rng.uniform(0.18, 0.3) * h
        a = np.deg2rad(rng.uniform(-12, 8))
        off = rng.uniform(-0.15, 0.15) * half
        v = np.array([np.cos(a), np.sin(a)])
        _seg(c, (mx + off, my) - v * half, (mx + off, my) + v * half, r)
    return np.round(c * 255).astype(img.dtype)
LETTERS = None        # (N, 28, 28) uint8 EMNIST-Buchstaben ohne ziffernaehnliche, set_letters()


def set_letters(imgs):
    global LETTERS
    LETTERS = imgs


# EMNIST Letters 1..26 = a..z (Gross/klein zusammen); ohne die, die wie Ziffern aussehen koennen
AMBIGUOUS = set("bgilosqz")    # b~6, g/q~9, i/l~1, o~0, s~5, z~2


def load_letters(split="train"):
    """EMNIST Letters (search/data, von NIST) als (N, 28, 28) uint8, aufrecht, ohne AMBIGUOUS."""
    import gzip
    from pathlib import Path
    d = Path(__file__).resolve().parent.parent / "data"
    with gzip.open(d / f"emnist-letters-{split}-images-idx3-ubyte.gz") as f:
        img = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28).transpose(0, 2, 1)
    with gzip.open(d / f"emnist-letters-{split}-labels-idx1-ubyte.gz") as f:
        lab = np.frombuffer(f.read(), np.uint8, offset=8)
    keep = np.array([chr(96 + c) not in AMBIGUOUS for c in lab])
    return np.ascontiguousarray(img[keep])
BG = 10
THRESHOLD = 96        # wie am Board eingestellt
MIN_RANGE = 64 / 4095  # Feeder-Standard (64 pro Sample von 4095)
MIN_CONTRAST = 1024 / 4095


def positions(n_px: int, B: int):
    """Fensteranfaenge in Bloecken, mittig verteilt."""
    span = n_px // B - GRID + 2 * PAD
    st = STRIDE[B]
    n = span // st + 1
    off = (span - (n - 1) * st) // 2 - PAD
    return off + st * np.arange(n)


def window_count():
    return sum(len(positions(W, B)) * len(positions(H, B)) for B in LEVELS)


def ink_box(img28: np.ndarray):
    ys, xs = np.nonzero(img28 > 25)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def render_digit(canvas, img28, fx, fy, S):
    """MNIST-Bild (0..255) bilinear als S x S px mit linker oberer Ecke (fx, fy) einzeichnen (max)."""
    x0, y0 = max(0, int(np.floor(fx))), max(0, int(np.floor(fy)))
    x1, y1 = min(W, int(np.ceil(fx + S))), min(H, int(np.ceil(fy + S)))
    if x1 <= x0 or y1 <= y0:
        return
    p = np.pad(img28.astype(np.float32) / 255.0, 1)

    def taps(a, f):
        c = np.clip((a + 0.5 - f) * GRID / S - 0.5 + 1, 0, GRID)
        i0 = np.floor(c).astype(int)
        return i0, np.minimum(i0 + 1, GRID + 1), (c - i0).astype(np.float32)

    ya, yb, wy = taps(np.arange(y0, y1), fy)
    xa, xb, wx = taps(np.arange(x0, x1), fx)
    top = p[ya][:, xa] * (1 - wx) + p[ya][:, xb] * wx
    bot = p[yb][:, xa] * (1 - wx) + p[yb][:, xb] * wx
    d = top * (1 - wy)[:, None] + bot * wy[:, None]
    np.maximum(canvas[y0:y1, x0:x1], d, out=canvas[y0:y1, x0:x1])


def draw_polyline(ink, pts, r):
    """Dicker Strich durch die Punkte (px), Radius r, Tinte 1 (lokal gerastert)."""
    pts = np.asarray(pts, np.float32)
    seg = [pts[0:1]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(2, int(np.hypot(*(b - a)) / max(0.5, r / 2)) + 1)
        seg.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
    p = np.concatenate(seg)
    x0, y0 = max(0, int(p[:, 0].min() - r - 1)), max(0, int(p[:, 1].min() - r - 1))
    x1, y1 = min(W, int(p[:, 0].max() + r + 2)), min(H, int(p[:, 1].max() + r + 2))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d2 = np.full(xx.shape, np.inf, np.float32)
    for px, py in p:
        np.minimum(d2, (xx - px) ** 2 + (yy - py) ** 2, out=d2)
    a = np.clip(r + 0.5 - np.sqrt(d2), 0, 1)   # weiche Kante
    np.maximum(ink[y0:y1, x0:x1], a, out=ink[y0:y1, x0:x1])


def _symbol(rng, kind):
    """Symbol als Liste von Polylinien in Einheitskoordinaten (-0.5 .. 0.5)."""
    t = np.linspace(0, 1, 24)
    if kind == "plus":
        return [[(-.5, 0), (.5, 0)], [(0, -.5), (0, .5)]]
    if kind == "x":
        return [[(-.5, -.5), (.5, .5)], [(-.5, .5), (.5, -.5)]]
    if kind == "arc":      # Bogen (Smiley-Mund, Klammer)
        a0 = rng.uniform(0, 2 * np.pi); a = a0 + t * rng.uniform(1.5, 3.5)
        return [np.c_[.5 * np.cos(a), .5 * np.sin(a)]]
    if kind == "smiley":   # zwei Punkte und ein Mund
        a = np.pi * (0.15 + 0.7 * t)
        return [[(-.2, -.3), (-.19, -.29)], [(.2, -.3), (.21, -.29)], np.c_[.4 * np.cos(a), .05 + .35 * np.sin(a)]]
    if kind == "wave":
        f = rng.uniform(1, 3)
        return [np.c_[t - .5, .2 * np.sin(2 * np.pi * f * t)]]
    if kind == "zigzag":
        n = int(rng.integers(3, 7)); x = np.linspace(-.5, .5, n)
        return [np.c_[x, np.where(np.arange(n) % 2, .25, -.25)]]
    if kind == "hook":     # Strich mit Haken
        a = np.pi * (1 + t)
        return [np.r_[[(.3, .5)], np.c_[.3 + .25 * np.cos(a[::-1]) - .25, -.25 + .25 * np.sin(a[::-1])][::-1], [(-.2, .5)]][:12]]
    if kind == "arrow":
        return [[(-.5, 0), (.5, 0)], [(.25, -.2), (.5, 0), (.25, .2)]]
    if kind == "hash":
        return [[(-.2, -.5), (-.25, .5)], [(.2, -.5), (.15, .5)], [(-.5, -.15), (.5, -.15)], [(-.5, .2), (.5, .2)]]
    if kind == "star":
        return [[(np.cos(a) * -.5, np.sin(a) * -.5), (np.cos(a) * .5, np.sin(a) * .5)]
                for a in np.pi * np.array([0, 1 / 3, 2 / 3])]
    if kind == "check":
        return [[(-.5, 0), (-.15, .4), (.5, -.5)]]
    if kind == "box":
        return [[(-.5, -.4), (.5, -.4), (.5, .4), (-.5, .4), (-.5, -.4)]]
    if kind == "dots":
        return [[(x, y), (x + .01, y + .01)] for x, y in rng.uniform(-.5, .5, (int(rng.integers(2, 5)), 2))]
    # "scribble": zufaellige glatte Kurve
    k = rng.uniform(-.5, .5, (int(rng.integers(4, 8)), 2))
    u = np.linspace(0, len(k) - 1, 40)
    return [np.c_[np.interp(u, np.arange(len(k)), k[:, 0]), np.interp(u, np.arange(len(k)), k[:, 1])]]


SYMBOLS = ("plus", "x", "arc", "smiley", "wave", "zigzag", "hook", "arrow", "hash", "star", "check",
           "box", "dots", "scribble", "scribble")


def _place(rng, bw, bh, taken, gap):
    for _ in range(20):
        gx0, gy0 = rng.uniform(2, W - 2 - bw), rng.uniform(2, H - 2 - bh)
        box = (gx0, gy0, gx0 + bw, gy0 + bh)
        if not any(box[0] < t[2] + gap and t[0] < box[2] + gap and box[1] < t[3] + gap and t[1] < box[3] + gap
                   for t in taken):
            return box
    return None


def add_distractors(rng, ink, gts, lmin, lmax, taken_extra=()):
    """Buchstaben, Symbole, Kritzel (keine Ziffern) neben die Ziffern; -> Liste ihrer Kaesten."""
    taken = [g[4:8] for g in gts] + list(taken_extra)
    out = []
    counts = [1, 2, 4, 6, 8, 10] if MORE_LETTERS else [0, 1, 2, 3, 4, 6]
    p_let = 0.75 if MORE_LETTERS else 0.5
    for _ in range(int(rng.choice(counts, p=[.2, .25, .2, .15, .1, .1]))):
        L = float(np.exp(rng.uniform(np.log(lmin), np.log(min(lmax, 300)))))
        if LETTERS is not None and rng.random() < p_let:
            img = LETTERS[rng.integers(len(LETTERS))]
            bx0, by0, bx1, by1 = ink_box(img)
            lm = max(bx1 - bx0, by1 - by0)
            S = L * GRID / lm
            bw, bh = (bx1 - bx0) * S / GRID, (by1 - by0) * S / GRID
            if bw > W - 4 or bh > H - 4:
                continue
            box = _place(rng, bw, bh, taken, 0.15 * L)
            if box is None:
                continue
            render_digit(ink, img, box[0] - bx0 * S / GRID, box[1] - by0 * S / GRID, S)
        else:
            kind = SYMBOLS[rng.integers(len(SYMBOLS))]
            asp = rng.uniform(0.5, 1.5)
            bw, bh = L * min(1, asp), L * min(1, 1 / asp)
            box = _place(rng, bw, bh, taken, 0.15 * L)
            if box is None:
                continue
            a = rng.uniform(-0.4, 0.4); ca, sa = np.cos(a), np.sin(a)
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            r = max(1.0, L * rng.uniform(0.04, 0.09))
            for line in _symbol(rng, kind):
                q = np.asarray(line, np.float32) * [bw - 2 * r, bh - 2 * r]
                draw_polyline(ink, np.c_[cx + q[:, 0] * ca - q[:, 1] * sa, cy + q[:, 0] * sa + q[:, 1] * ca], r)
        taken.append(box)
        out.append(box)
    return out


def _rows(rng, labels, pixels, ink, lmin, lmax, dist_out=None):
    """Dicht stehende Ziffernreihen wie auf einem beschriebenen Blatt (z. B. 3,14159 / 26535 / ...):
    eine Grundgroesse L0, Ziffern mit Luecken von 0.05..0.45 L0, Zeilenabstand 1.1..1.7 L0,
    gelegentlich Komma oder groessere Luecke. -> gts wie make_scene."""
    gts = []
    use_letters = LETTERS is not None and LETTER_ROWS > 0
    L0 = float(np.exp(rng.uniform(np.log(max(lmin, 40.0)), np.log(min(lmax, 180.0)))))
    pitch = L0 * rng.uniform(1.1, 1.7)
    y = rng.uniform(-0.3 * L0, 0.6 * L0)
    while y + L0 < H + 0.3 * L0:
        x = rng.uniform(-0.3 * L0, 0.25 * W)
        xend = W - rng.uniform(-0.3 * L0, 0.3 * W)
        gapf = rng.uniform(0.05, 0.45)
        p_letter = 0.0                                                 # Ziffernreihe
        if use_letters and rng.random() < LETTER_ROWS:
            p_letter = 0.35 if rng.random() < 0.5 else 1.0             # gemischt / Wort
        while True:
            letter = rng.random() < p_letter
            if letter:
                img = LETTERS[rng.integers(len(LETTERS))]
            else:
                dg, img = pick_digit(rng, labels, pixels)
            bx0, by0, bx1, by1 = ink_box(img)
            lm = max(bx1 - bx0, by1 - by0)
            L = L0 * rng.uniform(0.85, 1.15)
            S = L * GRID / lm
            bw, bh = (bx1 - bx0) * S / GRID, (by1 - by0) * S / GRID
            if x + bw > xend:
                break
            gy0 = y + (L0 - bh) + rng.uniform(-0.08, 0.08) * L0       # etwa auf einer Grundlinie
            box = (x, gy0, x + bw, gy0 + bh)
            render_digit(ink, img, x - bx0 * S / GRID, gy0 - by0 * S / GRID, S)
            if letter:
                if dist_out is not None:
                    dist_out.append(box)
            elif box[0] >= -0.25 * bw and box[2] <= W + 0.25 * bw and box[1] >= -0.25 * bh and box[3] <= H + 0.25 * bh:
                gts.append((dg, x + bw / 2, gy0 + bh / 2, L, *box))
            x += bw + gapf * L0 * rng.uniform(0.6, 1.4)
            u = rng.random()
            if u < 0.06:                                               # Komma
                r = max(1.0, 0.06 * L0)
                cx, cy = x - 0.5 * gapf * L0 + 0.15 * L0, y + L0
                draw_polyline(ink, np.array([[cx, cy], [cx - 0.08 * L0, cy + 0.25 * L0]], np.float32), r)
                x += 0.25 * L0
            elif u < 0.12:                                             # Wortluecke
                x += rng.uniform(0.5, 1.2) * L0
        y += pitch
    return gts


def make_scene(rng, labels, pixels, n_digits, lmin=30.0, lmax=420.0, clutter=True, distract_out=None,
               rows=False):
    """-> (Bild float32 H x W, Liste von (label, cx, cy, L, x0, y0, x1, y1)).
    distract_out: Liste, an die die Kaesten der Ablenker (DISTRACT) angehaengt werden.
    rows: statt n_digits verstreuter Ziffern dicht stehende Ziffernreihen (_rows)."""
    ink = np.zeros((H, W), np.float32)
    row_dist = []                          # Buchstaben in den Reihen
    gts = _rows(rng, labels, pixels, ink, lmin, lmax, row_dist) if rows else []
    if distract_out is not None:
        distract_out.extend(row_dist)
    tries = 0
    while not rows and len(gts) < n_digits and tries < 60:
        tries += 1
        dg, img = pick_digit(rng, labels, pixels)
        bx0, by0, bx1, by1 = ink_box(img)
        lm = max(bx1 - bx0, by1 - by0)
        L = float(np.exp(rng.uniform(np.log(lmin), np.log(lmax))))
        S = L * GRID / lm
        bw, bh = (bx1 - bx0) * S / GRID, (by1 - by0) * S / GRID
        if bw > W - 4 or bh > H - 4:
            continue
        gx0 = rng.uniform(2, W - 2 - bw)
        gy0 = rng.uniform(2, H - 2 - bh)
        box = (gx0, gy0, gx0 + bw, gy0 + bh)
        gap = 0.15 * L
        if any(box[0] < g[6] + gap and g[4] < box[2] + gap and box[1] < g[7] + gap and g[5] < box[3] + gap
               for g in gts):
            continue
        fx, fy = gx0 - bx0 * S / GRID, gy0 - by0 * S / GRID
        render_digit(ink, img, fx, fy, S)
        gts.append((dg, gx0 + bw / 2, gy0 + bh / 2, L, *box))
    if DISTRACT:
        boxes = add_distractors(rng, ink, gts, lmin, lmax, row_dist)
        if distract_out is not None:
            distract_out.extend(boxes)
    if clutter and rng.random() < 0.25:   # Kritzel: kurzer dicker Strich, keine Ziffer
        L = float(np.exp(rng.uniform(np.log(30), np.log(300))))
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        a = rng.uniform(0, np.pi)
        t = np.linspace(-0.5, 0.5, 200)[:, None]
        pts = np.hstack([x + t * L * np.cos(a), y + t * L * np.sin(a)])
        r = max(1.5, 0.06 * L)
        yy, xx = np.mgrid[0:H, 0:W]
        for px, py in pts[::10]:
            m = (xx - px) ** 2 + (yy - py) ** 2 < r * r
            ink[m] = 1.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (W / 2) ** 2
    paper = rng.uniform(0.6, 0.95) * (1 - rng.uniform(0, 0.35) * r2)
    paper = paper * (1 + rng.uniform(-0.1, 0.1) * (xx - W / 2) / W + rng.uniform(-0.1, 0.1) * (yy - H / 2) / H)
    if clutter and rng.random() < 0.3:    # weicher Schatten
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        sx, sy = rng.uniform(40, 250), rng.uniform(40, 250)
        paper = paper * (1 - rng.uniform(0.15, 0.4) * np.exp(-((xx - cx) / sx) ** 2 - ((yy - cy) / sy) ** 2))
    if clutter and rng.random() < 0.15:   # Papierkante: dunkler Tisch auf einer Seite
        e = rng.integers(4)
        d = rng.uniform(10, 120)
        mask = [xx < d, xx > W - d, yy < d, yy > H - d][e]
        paper = np.where(mask, paper * rng.uniform(0.2, 0.5), paper)
    img = paper * (1 - rng.uniform(0.7, 0.9) * ink)
    img = img + rng.normal(0, 0.01, img.shape)
    return np.clip(img, 0, 1).astype(np.float32), gts


def level_windows(img, B):
    """-> (Fenster [ny, nx, 28, 28] Blockmittel, xs, ys in Bloecken)."""
    blocks = img[: H // B * B, : W // B * B].reshape(H // B, B, W // B, B).mean(axis=(1, 3))
    if PAD:
        blocks = np.pad(blocks, PAD, constant_values=np.nan)   # ausserhalb: NaN -> Papier
    xs, ys = positions(W, B), positions(H, B)
    v = np.lib.stride_tricks.sliding_window_view(blocks, (GRID, GRID))
    return v[ys + PAD][:, xs + PAD], xs, ys


def preprocess(win, threshold=THRESHOLD):
    """Fenster (..., 28, 28) Helligkeit -> (uint8 0 = Papier .. 255 = Tinte, Kontrast zu klein)."""
    lo = np.nanmin(win, axis=(-2, -1), keepdims=True)
    hi = np.nanmax(win, axis=(-2, -1), keepdims=True)
    if PAD:
        win = np.where(np.isnan(win), hi, win)
    r = np.maximum(hi - lo, MIN_RANGE)
    v = np.floor(255.0 * np.clip(hi - win, 0, None) / r).clip(0, 255)
    v[v < threshold] = 0
    low = (hi - lo)[..., 0, 0] < MIN_CONTRAST
    v = v.astype(np.uint8)
    if CENTER:
        v = center_windows(v)
    return v, low


def center_windows(v):
    """Wie Feeder 2b: dx = 14 - round(SX / S) (halb auf), Bild verschieben, aussen 0."""
    shp = v.shape
    v = v.reshape(-1, GRID, GRID)
    w = v.astype(np.int64)
    S = w.sum(axis=(1, 2))
    ar = np.arange(GRID)
    SX = (w.sum(axis=1) * ar).sum(axis=1)
    SY = (w.sum(axis=2) * ar).sum(axis=1)
    Sd = np.maximum(S, 1)
    dx = np.where(S > 0, GRID // 2 - (SX + S // 2) // Sd, 0)
    dy = np.where(S > 0, GRID // 2 - (SY + S // 2) // Sd, 0)
    out = np.zeros_like(v)
    for ddx, ddy in set(zip(dx.tolist(), dy.tolist())):
        m = (dx == ddx) & (dy == ddy)
        src = v[m]
        dst = np.zeros_like(src)
        ys0, ys1 = max(0, -ddy), GRID - max(0, ddy)
        xs0, xs1 = max(0, -ddx), GRID - max(0, ddx)
        dst[:, ys0 + ddy:ys1 + ddy, xs0 + ddx:xs1 + ddx] = src[:, ys0:ys1, xs0:xs1]
        out[m] = dst
    return out.reshape(shp)


def window_labels(gts, B, xs, ys):
    """Label pro Fenster [ny, nx]: 0..9, BG, -1 = egal."""
    lab = np.full((len(ys), len(xs)), BG, np.int64)
    wcx = (xs + GRID / 2) * B
    wcy = (ys + GRID / 2) * B
    t = STRIDE[B] * B / 2          # halber Schritt: jede Ziffer trifft ein Fenster
    for (d, cx, cy, L, *_box) in gts:
        dx = np.abs(cx - wcx)[None, :]
        dy = np.abs(cy - wcy)[:, None]
        if 12 * B <= L < 32 * B:
            near = (dx <= t + B) & (dy <= t + B)
            lab[near & (lab == BG)] = -1
        if 14 * B <= L < 28 * B:
            pos = (dx <= t) & (dy <= t)
            lab[pos] = d
    return lab


def window_boxes(B, xs, ys):
    """Fensterrahmen in px [ny, nx, 4] (x0, y0, x1, y1)."""
    X = np.broadcast_to(xs[None, :] * B, (len(ys), len(xs)))
    Y = np.broadcast_to(ys[:, None] * B, (len(ys), len(xs)))
    s = GRID * B
    return np.stack([X, Y, X + s, Y + s], axis=-1).astype(np.float32)


def scene_windows(img, gts=None, threshold=THRESHOLD):
    """Alle Fenster einer Szene: (v [N, 784] uint8, low [N], level-B [N], box [N, 4], label [N] oder None)."""
    vs, lows, bs, boxes, labs = [], [], [], [], []
    for B in LEVELS:
        win, xs, ys = level_windows(img, B)
        v, low = preprocess(win, threshold)
        vs.append(v.reshape(-1, GRID * GRID)); lows.append(low.reshape(-1))
        bs.append(np.full(low.size, B)); boxes.append(window_boxes(B, xs, ys).reshape(-1, 4))
        if gts is not None:
            labs.append(window_labels(gts, B, xs, ys).reshape(-1))
    return (np.concatenate(vs), np.concatenate(lows), np.concatenate(bs), np.concatenate(boxes),
            np.concatenate(labs) if gts is not None else None)
