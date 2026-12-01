#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""iPad test bench server: shows MNIST test digits on an iPad under the camera (docs/design.md, "Test bench with an iPad").

The iPad opens http://<laptop>:8765/ in Safari; the page shows one square image at a time, at
the size and position set once in its alignment mode (stored on the iPad). cam_hitrate.py
--display ipad sets the images through the JSON API and measures each one over SSH.

Usage (from the repository root; numpy is needed for rendering):
    uv run --project pytorch python hw/cam/test/ipad_server.py [--port 8765] [--csv data/mnist_test.csv]
        [--train-csv data/mnist_train.csv]
    (or: make cam-ipad-server)

Fedora's firewall blocks the port by default; open it for the session with
    sudo firewall-cmd --add-port=8765/tcp            (gone after a reboot or firewall reload)

API:
    GET  /                          the page
    GET  /api/current?after=N       long poll (10 s): {"id", "mode": "image"|"align", "png"}
    GET  /img/N.png                 raster of image N (8-bit gray, 560x560)
    POST /api/shown {"id": N}       the page has image N on screen
    POST /api/set {"mnist_index", "dx", "dy", "scale"[, "set": "test"|"train"]} -> {"id": N}
                                    (set "train": the training images, for camera recordings)
    POST /api/set_multi {"digits": [{"mnist_index", "dx", "dy", "scale"}, ...][, "set"]} -> {"id": N}
                                    several digits in one image (their ink overlaid; dx, dy, scale
                                    of each as for /api/set: place them side by side with dx)
    POST /api/align                 back to the alignment pattern -> {"id": N}
    GET  /api/state                 {"current", "shown", "mode"}
    GET  /api/wait_shown?id=N&timeout=S   long poll until image N is shown: {"shown": bool}
"""

import argparse
import json
import struct
import subprocess
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "pytorch" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_cards import GRID, PX_PER_CELL, render  # noqa: E402
from mnist_mlp.data import load_csv  # noqa: E402


def png_gray(img: np.ndarray) -> bytes:
    """8-bit grayscale PNG, no external libraries."""
    h, w = img.shape
    raw = b"".join(b"\x00" + row.tobytes() for row in img.astype(np.uint8))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class Bench:
    def __init__(self, pixels: np.ndarray, train: np.ndarray | None = None):
        self.sets = {"test": pixels, "train": train if train is not None else pixels[:0]}
        self.pixels = pixels
        self.cond = threading.Condition()
        self.current = 0
        self.mode = "align"
        self.shown = -1
        self.images: dict[int, bytes] = {}

    def set_image(self, mnist_index: int, dx: float, dy: float, scale: float, which: str = "test") -> int:
        return self.set_multi([(mnist_index, dx, dy, scale)], which)

    def set_multi(self, digits: list, which: str = "test") -> int:
        """Several digits (mnist_index, dx, dy, scale) in one image, their ink overlaid."""
        ink = np.zeros((GRID * PX_PER_CELL, GRID * PX_PER_CELL))
        for mnist_index, dx, dy, scale in digits:
            ink = np.maximum(ink, render(self.sets[which][mnist_index].reshape(GRID, GRID) / 255.0, dx, dy, scale))
        png = png_gray(np.round(255 * (1 - ink)))
        with self.cond:
            self.current += 1
            self.mode = "image"
            self.images = {k: v for k, v in self.images.items() if k > self.current - 4}
            self.images[self.current] = png
            self.cond.notify_all()
            return self.current

    def set_align(self) -> int:
        with self.cond:
            self.current += 1
            self.mode = "align"
            self.cond.notify_all()
            return self.current

    def state(self) -> dict:
        d = {"id": self.current, "mode": self.mode, "shown": self.shown}
        if self.mode == "image":
            d["png"] = f"/img/{self.current}.png"
        return d


PAGE = """<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<title>Kamera-Prüfstand</title>
<style>
  html, body { margin: 0; height: 100%; background: #fff; overflow: hidden;
               touch-action: none; user-select: none; -webkit-user-select: none;
               -webkit-touch-callout: none; font: 16px -apple-system, sans-serif; }
  #sq { position: absolute; }
  #sq img { width: 100%; height: 100%; display: block; }
  #sq.align { outline: 2px solid #000; }
  #sq.align::before, #sq.align::after { content: ""; position: absolute; background: #000; }
  #sq.align::before { left: 50%; top: 0; width: 1px; height: 100%; }
  #sq.align::after { top: 50%; left: 0; height: 1px; width: 100%; }
  #ctl { position: fixed; left: 8px; bottom: 8px; display: flex; flex-wrap: wrap; gap: 6px;
         max-width: 300px; background: #f2f2f2; padding: 8px; border-radius: 10px; }
  #ctl button { font-size: 20px; min-width: 52px; height: 44px; }
  #ctl span { width: 100%; font-size: 13px; color: #555; }
  #ctl.hidden { display: none; }
  #wake { position: fixed; left: 0; top: 0; width: 60px; height: 60px; }
</style></head>
<body>
<div id="sq" class="align"><img id="img" alt=""></div>
<div id="wake"></div>
<div id="ctl">
  <span id="info"></span>
  <button data-a="size" data-d="-1">&minus;</button><button data-a="size" data-d="1">+</button>
  <button data-a="x" data-d="-1">&larr;</button><button data-a="x" data-d="1">&rarr;</button>
  <button data-a="y" data-d="-1">&uarr;</button><button data-a="y" data-d="1">&darr;</button>
  <button id="step">&times;1</button><button id="lock">Fertig</button>
  <span>Ausrichten: Quadrat auf das grüne Fenster der HDMI-Vorschau legen. Bedienfeld wieder
  einblenden: oben links tippen.</span>
</div>
<script>
const sq = document.getElementById("sq"), img = document.getElementById("img");
const ctl = document.getElementById("ctl"), info = document.getElementById("info");
const geo = JSON.parse(localStorage.getItem("geo") || "null") ||
  { size: 390, x: Math.round((innerWidth - 390) / 2), y: Math.round((innerHeight - 390) / 2) };
let step = 1;
function place() {
  Object.assign(sq.style, { left: geo.x + "px", top: geo.y + "px", width: geo.size + "px", height: geo.size + "px" });
  info.textContent = `Größe ${geo.size}, x ${geo.x}, y ${geo.y} (CSS-Pixel)`;
  localStorage.setItem("geo", JSON.stringify(geo));
}
for (const b of ctl.querySelectorAll("button[data-a]"))
  b.addEventListener("click", () => {
    const a = b.dataset.a, d = Number(b.dataset.d) * step;
    if (a === "size") { geo.size += 2 * d; geo.x -= d; geo.y -= d; } else geo[a] += d;
    place();
  });
document.getElementById("step").addEventListener("click", e => {
  step = step === 1 ? 10 : 1; e.target.textContent = "\\u00d7" + step;
});
document.getElementById("lock").addEventListener("click", () => ctl.classList.add("hidden"));
document.getElementById("wake").addEventListener("click", () => ctl.classList.remove("hidden"));
async function keepAwake() {
  try { if (navigator.wakeLock) await navigator.wakeLock.request("screen"); } catch (e) {}
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) keepAwake(); });
keepAwake();
const frames = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
async function shown(id) {
  await frames();
  await fetch("/api/shown", { method: "POST", body: JSON.stringify({ id }) });
}
async function loop() {
  let id = -1;
  for (;;) {
    try {
      const r = await fetch("/api/current?after=" + id, { cache: "no-store" });
      const s = await r.json();
      if (s.id === id) continue;
      id = s.id;
      if (s.mode === "align") {
        sq.classList.add("align"); img.removeAttribute("src"); await shown(id);
      } else {
        sq.classList.remove("align");
        await new Promise((ok, bad) => { img.onload = ok; img.onerror = bad; img.src = s.png; });
        await shown(id);
      }
    } catch (e) { await new Promise(r => setTimeout(r, 1000)); }
  }
}
place();
loop();
</script></body></html>
"""


def make_handler(bench: Bench):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # long polls would flood the terminal
            pass

        def reply(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def json(self, obj, code: int = 200):
            self.reply(code, json.dumps(obj).encode(), "application/json")

        def body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/":
                self.reply(200, PAGE.encode(), "text/html; charset=utf-8")
            elif u.path == "/api/current":
                after = int(q.get("after", ["-1"])[0])
                with bench.cond:
                    bench.cond.wait_for(lambda: bench.current != after, timeout=10)
                    s = bench.state()
                self.json(s)
            elif u.path == "/api/state":
                with bench.cond:
                    s = bench.state()
                self.json({"current": s["id"], "shown": s["shown"], "mode": s["mode"]})
            elif u.path == "/api/wait_shown":
                want = int(q.get("id", ["-1"])[0])
                timeout = min(float(q.get("timeout", ["5"])[0]), 30.0)
                with bench.cond:
                    ok = bench.cond.wait_for(lambda: bench.shown >= want, timeout=timeout)
                self.json({"shown": bool(ok)})
            elif u.path.startswith("/img/") and u.path.endswith(".png"):
                try:
                    n = int(u.path[5:-4])
                except ValueError:
                    n = -1
                with bench.cond:
                    png = bench.images.get(n)
                if png is None:
                    self.json({"error": "no such image"}, 404)
                else:
                    self.reply(200, png, "image/png")
            else:
                self.json({"error": "not found"}, 404)

        def do_POST(self):
            u = urlparse(self.path)
            try:
                d = self.body()
                if u.path == "/api/set":
                    idx = int(d["mnist_index"])
                    which = str(d.get("set", "test"))
                    if which not in bench.sets:
                        raise ValueError("set must be test or train")
                    if not 0 <= idx < len(bench.sets[which]):
                        raise ValueError(f"mnist_index out of range for the {which} set")
                    n = bench.set_image(idx, float(d.get("dx", 0)), float(d.get("dy", 0)),
                                        float(d.get("scale", 1)), which)
                    self.json({"id": n})
                elif u.path == "/api/set_multi":
                    which = str(d.get("set", "test"))
                    if which not in bench.sets:
                        raise ValueError("set must be test or train")
                    ds = d["digits"]
                    if not 1 <= len(ds) <= 6:
                        raise ValueError("1 to 6 digits")
                    items = []
                    for e in ds:
                        idx = int(e["mnist_index"])
                        if not 0 <= idx < len(bench.sets[which]):
                            raise ValueError(f"mnist_index out of range for the {which} set")
                        items.append((idx, float(e.get("dx", 0)), float(e.get("dy", 0)), float(e.get("scale", 1))))
                    self.json({"id": bench.set_multi(items, which)})
                elif u.path == "/api/align":
                    self.json({"id": bench.set_align()})
                elif u.path == "/api/shown":
                    with bench.cond:
                        bench.shown = max(bench.shown, int(d["id"]))
                        bench.cond.notify_all()
                    self.json({"ok": True})
                else:
                    self.json({"error": "not found"}, 404)
            except (KeyError, ValueError, json.JSONDecodeError) as e:
                self.json({"error": str(e)}, 400)

    return Handler


def lan_addresses() -> list[str]:
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=2).stdout
        return [a for a in out.split() if ":" not in a]
    except (OSError, subprocess.SubprocessError):
        return []


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="0.0.0.0", help="address to listen on (default all)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--csv", type=Path, default=ROOT / "data/mnist_test.csv")
    ap.add_argument("--train-csv", type=Path, default=ROOT / "data/mnist_train.csv",
                    help="training images for set 'train' (camera recordings); skipped if missing")
    args = ap.parse_args()

    t = time.time()
    _, pixels = load_csv(args.csv)
    train = load_csv(args.train_csv)[1] if args.train_csv.exists() else None
    print(f"{len(pixels)} test + {0 if train is None else len(train)} training images "
          f"({time.time() - t:.1f} s)")
    bench = Bench(pixels, train)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(bench))
    srv.daemon_threads = True
    for a in lan_addresses() or ["<laptop-ip>"]:
        print(f"iPad: open http://{a}:{args.port}/ in Safari")
    print(f"(firewall: sudo firewall-cmd --add-port={args.port}/tcp)  Ctrl-C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
