"""Ziffern einer Aufnahme finden (nur numpy): Tinte -> Komponenten -> Zeilen -> Lesereihenfolge.
-> Kaesten (x0, y0, x1, y1) in 640 x 480 px."""
import sys, numpy as np
from collections import deque
def quads(pgm):
    d = open(pgm, 'rb').read()
    return np.frombuffer(d, '>u2', offset=len(d) - 2 * 320 * 240).reshape(240, 320).astype(float)
def segment(pgm):
    q = quads(pgm)
    k = 16                                                   # Papier: Maximum in 16x16-Kacheln, glatt
    t = q.reshape(240 // k, k, 320 // k, k).max(axis=(1, 3))
    bg = np.kron(t, np.ones((k, k)))
    ink = q < 0.72 * bg
    lab = np.zeros(ink.shape, int); n = 0; boxes = []
    for y, x in zip(*np.nonzero(ink)):
        if lab[y, x]: continue
        n += 1; lab[y, x] = n; dq = deque([(y, x)]); pts = []
        while dq:
            cy, cx = dq.popleft(); pts.append((cy, cx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < 240 and 0 <= nx < 320 and ink[ny, nx] and not lab[ny, nx]:
                        lab[ny, nx] = n; dq.append((ny, nx))
        p = np.array(pts); y0, x0 = p.min(0); y1, x1 = p.max(0) + 1
        if len(p) < 30 or max(y1 - y0, x1 - x0) < 8 or y1 - y0 > 200 or x1 - x0 > 200: continue
        if x0 == 0 or y0 == 0 or x1 == 320 or y1 == 240: continue          # Papierkante / Tisch
        boxes.append((x0 * 2, y0 * 2, x1 * 2, y1 * 2))
    boxes.sort(key=lambda b: (b[1] + b[3]) / 2)
    rows, cur = [], []
    for b in boxes:
        if cur and (b[1] + b[3]) / 2 - np.mean([(c[1] + c[3]) / 2 for c in cur]) > 0.5 * (b[3] - b[1]):
            rows.append(cur); cur = []
        cur.append(b)
    if cur: rows.append(cur)
    return [b for r in rows for b in sorted(r)]
if __name__ == "__main__":
    bs = segment(sys.argv[1]); print(len(bs))
    for b in bs: print(b)
