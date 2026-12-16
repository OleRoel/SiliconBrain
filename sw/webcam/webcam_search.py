#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Ziffernsuche auf einem Webcam-Bild, in Software (hw_model.py, bit-genau wie cam_search).

Erster Schritt zu einer Version ohne FPGA (PC, spaeter Raspberry Pi). Holt ein Bild von einer
V4L2-Kamera, rechnet es in die 320 x 240 Quads der D5M-Vorschau um, sucht mit dem Netz und
schreibt das Bild mit den Kaesten, die Quads (PGM wie 'nncore cam grab') und die Treffer.

    cd SiliconBrain/pytorch
    uv run --no-sync python ../sw/webcam/webcam_search.py --list
    uv run --no-sync python ../sw/webcam/webcam_search.py --device C925e [--size 1920x1080 --crop X,Y,W,H] [--frames 5] [--out DIR]
    uv run --no-sync python ../sw/webcam/webcam_search.py --pgm search/grabs/real/x.pgm  # ohne Kamera

Quads: die Webcam liefert gamma-kodiertes 8-bit-RGB, die D5M lineare 12-bit-Bayer-Werte.
q = R + 2 G + B eines auf 320 x 240 gemittelten Bildes (0..1020, ~ 10 bit wie (R+G+G+B)/16);
--linear rechnet vorher das sRGB-Gamma heraus. Die Normierung pro Fenster (Kontrast auf 0..255)
faengt den Rest weitgehend ab, ob es reicht, zeigt der Versuch.
(--no-sync: opencv-python-headless ist nur mit 'uv pip install' im venv, nicht in pyproject.)
"""
import argparse
import sys
import time
from pathlib import Path

import os

import numpy as np

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pytorch/search/scripts"))
import hw_model  # noqa: E402
import search_lib  # noqa: E402

QW, QH = hw_model.QW, hw_model.QH
LV = {24: 0, 16: 1, 8: 2, 4: 3, 2: 4}


def find_device(spec):
    """Kamera als Nummer (4) oder als Teil des Namens (C925e) -> Nummer oder None; beim Namen der
    erste Knoten mit Bildern (index 0), so bleibt sie nach einem neuen Anstecken dieselbe."""
    if isinstance(spec, int) or str(spec).isdigit():
        return int(spec)
    for d in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda d: int(d.name[5:])):
        try:
            if spec.lower() in (d / "name").read_text().lower() and (d / "index").read_text().strip() == "0":
                return int(d.name[5:])
        except OSError:
            pass
    return None


def list_devices():
    import cv2
    for dev in sorted(Path("/dev").glob("video*")):
        n = int(dev.name[5:])
        name = Path(f"/sys/class/video4linux/{dev.name}/name")
        cap = cv2.VideoCapture(n, cv2.CAP_V4L2)
        ok = cap.isOpened() and cap.read()[0]
        info = ""
        if ok:
            info = f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))} x {int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
        cap.release()
        print(f"{n}: {name.read_text().strip() if name.exists() else '?'}"
              f"  {'Bilder: ' + info if ok else '(keine Bilder: Metadaten/IR oder belegt)'}")


class Camera:
    """V4L2-Kamera, einmal geoeffnet. size: Aufnahmeaufloesung; crop (x, y, w, h, in Pixeln der
    Aufnahme, nach dem Drehen) wird auf 640 x 480 skaliert (ohne crop: das ganze Bild, mittig auf
    4:3 beschnitten). manual: nach dem Einschwingen Belichtung, Fokus und Weissabgleich mit den
    gerade eingeregelten Werten festhalten; close() schaltet die Automatik wieder ein (die C925e
    behaelt die Einstellung sonst ueber das Programmende hinaus)."""

    def __init__(self, device, size=(640, 480), crop=None, rotate=0, warmup=30, manual=False,
                 reconnect=False):
        import cv2
        self.cv2, self.crop, self.rotate, self.manual = cv2, crop, rotate, manual
        self.device, self.size, self.warmup, self.reconnect = device, size, warmup, reconnect
        self.open()

    def open(self):
        cv2 = self.cv2
        n = find_device(self.device)
        self.cap = cv2.VideoCapture(n, cv2.CAP_V4L2) if n is not None else None
        if self.cap is None or not self.cap.isOpened():
            raise OSError(f"Kamera {self.device} laesst sich nicht oeffnen")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.auto(True)
        manual, warmup = self.manual, self.warmup
        for _ in range(warmup):
            self.cap.read()
        if manual:
            c = cv2
            vals = {p: self.cap.get(p) for p in (c.CAP_PROP_EXPOSURE, c.CAP_PROP_FOCUS, c.CAP_PROP_WB_TEMPERATURE)}
            self.auto(False)
            for p, v in vals.items():
                self.cap.set(p, v)
            for _ in range(5):
                self.cap.read()

    def auto(self, on):
        c = self.cv2
        self.cap.set(c.CAP_PROP_AUTO_EXPOSURE, 3 if on else 1)     # V4L2: 3 = Automatik, 1 = manuell
        self.cap.set(c.CAP_PROP_AUTOFOCUS, 1 if on else 0)
        self.cap.set(c.CAP_PROP_AUTO_WB, 1 if on else 0)

    def full(self):
        """-> ganzes Kamerabild (BGR, nach rotate)."""
        cv2 = self.cv2
        self.cap.grab()                      # ein altes Bild im Puffer verwerfen
        ok, img = self.cap.read()
        while not ok:
            if not self.reconnect:
                sys.exit("Kamera: kein Bild")
            # USB-Abbruch (Kabel bewegt): die Kamera meldet sich oft unter einer neuen Nummer an
            print("Kamera: kein Bild, oeffne neu", file=sys.stderr, flush=True)
            self.cap.release()
            time.sleep(1)
            try:
                self.open()
                ok, img = self.cap.read()
            except OSError:
                pass
        if self.rotate:
            img = cv2.rotate(img, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                                   270: cv2.ROTATE_90_COUNTERCLOCKWISE}[self.rotate])
        return img

    def read(self):
        """-> BGR-Bild 640 x 480 (uint8)."""
        return crop_vga(self.full(), self.crop)

    def close(self):
        if self.manual:
            self.auto(True)
        self.cap.release()


def crop_vga(img, crop):
    """Ausschnitt crop = (x, y, w, h) (None: das ganze Bild, mittig auf 4:3) -> 640 x 480."""
    import cv2
    if crop:
        x, y, w, h = crop
        img = img[y:y + h, x:x + w]
    else:
        h, w = img.shape[:2]
        cw, ch = min(w, h * 4 // 3), min(h, w * 3 // 4)
        img = img[(h - ch) // 2:(h + ch) // 2, (w - cw) // 2:(w + cw) // 2]
    if img.shape[:2] != (480, 640):
        img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
    return img


def load_net(path):
    """-> forward(x) fuer hw_model.search (Q8.8, bit-genau), search_lib passend eingestellt."""
    from eval_search import FRAC, q_forward
    from mnist_mlp import fixed
    from mnist_mlp.train import float_ops
    from train_search import hw_net, load_model
    model, cfg = load_model(path)
    search_lib.configure(**cfg)
    qops = fixed.quantize_ops(float_ops(hw_net(model)), FRAC)
    return qops, lambda x: q_forward(qops, x)


def make_search(engine, model, threads=0):
    """-> (search(q, margin, threshold, stats) -> Treffer wie hw_model.search, Name).
    engine: c (sw/build/libsearch.so, 'make search-c'), python (hw_model + PyTorch) oder auto
    (c, wenn gebaut). Beide liefern dieselben Treffer (check_c.py)."""
    if engine in ("c", "auto"):
        import csearch
        try:
            cs = csearch.CSearch()
        except FileNotFoundError:
            if engine == "c":
                raise
        else:
            def run_c(q, margin, threshold, stats):
                d = cs.search(q, margin=margin, threshold=threshold, threads=threads)
                stats.update(windows=cs.stats.windows, run=cs.stats.run, threads=cs.stats.threads)
                return d
            n = threads or os.cpu_count()
            return run_c, f"C, {n} Threads" if cs.parallel else "C, 1 Thread"
    qops, forward = load_net(model)

    def run_py(q, margin, threshold, stats):
        return hw_model.search(q, qops, forward, margin=margin, threshold=threshold, stats=stats)
    return run_py, "Python"


def quads(img, linear):
    """BGR 640 x 480 -> Quads [240, 320] int64, 0..1020."""
    f = img.astype(np.float64) / 255
    if linear:
        f = np.where(f <= 0.04045, f / 12.92, ((f + 0.055) / 1.055) ** 2.4)
    f = f.reshape(QH, 2, QW, 2, 3).mean(axis=(1, 3))
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    return np.round((r + 2 * g + b) * 255).astype(np.int64)


def read_pgm(path):
    d = path.read_bytes()
    return np.frombuffer(d, ">u2", offset=len(d) - 2 * QW * QH).reshape(QH, QW).astype(np.int64)


def write_pgm(path, q):
    path.write_bytes(f"P5\n{QW} {QH}\n1023\n".encode() + q.astype(">u2").tobytes())


def draw(q, dets, path):
    import cv2
    g = np.clip(q * 255 // 1020, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(cv2.resize(g, (640, 480), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    for dg, cx, cy, s, sc, B in dets:
        h = s // 2
        cv2.rectangle(img, (cx - h, cy - h), (cx + h, cy + h), (0, 0, 255), 2)
        cv2.putText(img, str(dg), (cx - h + 3, cy - h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(str(path), img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="Kameras auflisten")
    ap.add_argument("--device", default="0", help="Nummer (/dev/videoN) oder Teil des Namens, z. B. C925e")
    ap.add_argument("--pgm", type=Path, help="Quads aus einem Grab statt der Kamera")
    ap.add_argument("--model", type=Path, default=ROOT / "pytorch/search/runs/realdct8.pt")
    ap.add_argument("--margin", type=int, default=384, help="wie SEARCH_MARGIN auf dem Board")
    ap.add_argument("--threshold", type=int, default=96)
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--size", default="640x480", help="Aufnahmeaufloesung, z. B. 1920x1080")
    ap.add_argument("--crop", help="x,y,w,h in Pixeln der Aufnahme (nach --rotate), wird 640 x 480")
    ap.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270))
    ap.add_argument("--raw", action="store_true", help="zusaetzlich das ganze Kamerabild speichern")
    ap.add_argument("--linear", action="store_true", help="sRGB-Gamma herausrechnen")
    ap.add_argument("--engine", default="auto", choices=("auto", "c", "python"),
                    help="Suche in C (libsearch.so) oder Python; auto: C, wenn gebaut")
    ap.add_argument("--threads", type=int, default=0, help="C: Threads (0: alle)")
    ap.add_argument("--manual", action="store_true", help="Fokus/Belichtung/WB nach dem Einschwingen festhalten")
    ap.add_argument("--out", type=Path, default=Path("/tmp/webcam_search"))
    a = ap.parse_args()
    if a.list:
        return list_devices()

    search, engine = make_search(a.engine, a.model, a.threads)
    print(f"Suche: {engine}")
    a.out.mkdir(parents=True, exist_ok=True)
    cam = None
    if not a.pgm:
        try:
            cam = Camera(a.device, tuple(map(int, a.size.split("x"))),
                         tuple(map(int, a.crop.split(","))) if a.crop else None, a.rotate, a.warmup, a.manual)
        except OSError as e:
            sys.exit(str(e))
        if a.raw:
            import cv2
            ok, img = cam.cap.read()
            cv2.imwrite(str(a.out / "raw.jpg"), img)

    for i in range(a.frames):
        t0 = time.perf_counter()
        if a.pgm:
            q = read_pgm(a.pgm)
        else:
            q = quads(cam.read(), a.linear)
        t1 = time.perf_counter()
        stats = {}
        dets = search(q, a.margin, a.threshold, stats)
        t2 = time.perf_counter()
        stem = a.out / f"frame{i:03d}"
        write_pgm(stem.with_suffix(".pgm"), q)
        draw(q, dets, stem.with_suffix(".png"))
        stem.with_suffix(".txt").write_text("".join(f"{dg} {LV[B]} {cx} {cy} {sc}\n"
                                                    for dg, cx, cy, _s, sc, B in dets))
        print(f"{stem.name}: Bild {1e3 * (t1 - t0):.0f} ms, Suche {1e3 * (t2 - t1):.0f} ms "
              f"({stats['run']} von {stats['windows']} Fenstern gerechnet), {len(dets)} Treffer: "
              + " ".join(str(d[0]) for d in sorted(dets, key=lambda d: (d[2] // 40, d[1]))))
    if cam:
        cam.close()


if __name__ == "__main__":
    main()
