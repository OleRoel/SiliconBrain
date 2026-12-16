#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Web-Interface fuer die Ziffernsuche mit einer Webcam (ohne FPGA), nur Python-Standardbibliothek
plus OpenCV/numpy/torch wie webcam_search.py.

    cd SiliconBrain/pytorch
    uv run --no-sync python ../sw/webcam/webcam_server.py --device C925e [--port 8025] [--host 127.0.0.1]

Seite: http://127.0.0.1:8025/ -- links das ganze Kamerabild mit dem Ausschnitt (per Maus neu
aufziehen, immer 4:3), rechts der Ausschnitt in 640 x 480 mit den Kaesten, darunter die Treffer
und Regler (Vorsprung, Schwelle, Drehung, Fokus: Autofokus, neu fokussieren oder fest). Die Einstellungen stehen in
~/.config/siliconbrain-webcam.json.

Endpunkte: /full.mjpg, /result.mjpg (MJPEG), /state (JSON), POST /settings (JSON).
--host 0.0.0.0 macht die Seite im Netz sichtbar (z. B. auf dem Raspberry Pi); ohne Anmeldung.
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

import webcam_search as ws

CONFIG = Path.home() / ".config/siliconbrain-webcam.json"
DEFAULTS = {"crop": None, "margin": 384, "threshold": 96, "rotate": 0, "focus": None}  # focus None: Autofokus
PREVIEW_W = 960


class Engine:
    """Ein Thread: Bild holen, Suche, Ergebnis-JPEGs; die HTTP-Threads lesen nur."""

    def __init__(self, a):
        self.a = a
        self.settings = dict(DEFAULTS)
        if CONFIG.exists():
            self.settings.update(json.loads(CONFIG.read_text()))
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.seq = 0
        self.full_jpg = self.result_jpg = None
        self.state = {}
        self.search, self.engine = ws.make_search(a.engine, a.model, a.threads)
        self.cam = ws.Camera(a.device, tuple(map(int, a.size.split("x"))), None,
                             self.settings["rotate"], a.warmup, a.manual, reconnect=True)
        self.cam_ops = ["focus"]                # im Kamera-Thread ausfuehren (OpenCV ist nicht threadsicher)

    def update(self, new):
        with self.lock:
            s = dict(self.settings)
            for k in DEFAULTS:
                if k in new:
                    s[k] = new[k]
            s["margin"] = max(0, min(65535, int(s["margin"])))
            s["threshold"] = max(0, min(255, int(s["threshold"])))
            s["rotate"] = int(s["rotate"]) if int(s["rotate"]) in (0, 90, 180, 270) else 0
            if s["crop"] is not None:
                s["crop"] = [int(v) for v in s["crop"]]
            if s["focus"] is not None:
                s["focus"] = max(0, min(255, int(s["focus"])))
            if s["focus"] != self.settings["focus"]:
                self.cam_ops.append("focus")
            if new.get("refocus"):
                self.cam_ops.append("refocus")
            if s["rotate"] != self.settings["rotate"]:
                s["crop"] = None                       # alter Ausschnitt passt nicht mehr
            self.settings = s
            self.cam.rotate = s["rotate"]
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(json.dumps(s))

    def clamp_crop(self, crop, w, h):
        if not crop:
            return None
        x, y, cw, ch = crop
        cw = max(64, min(cw, w, h * 4 // 3))
        ch = cw * 3 // 4
        x = max(0, min(x, w - cw))
        y = max(0, min(y, h - ch))
        return [x, y, cw, ch]

    def camera_ops(self, s):
        """Fokus: fest (Wert) oder Autofokus; refocus schaltet den Autofokus kurz aus und wieder
        ein, damit er neu sucht (die C925e bleibt nach einer Hand im Bild oft unscharf stehen)."""
        cap, c = self.cam.cap, cv2
        with self.lock:
            ops, self.cam_ops = self.cam_ops, []
        for op in ops:
            if op == "focus":
                if s["focus"] is None:
                    cap.set(c.CAP_PROP_AUTOFOCUS, 1)
                else:
                    cap.set(c.CAP_PROP_AUTOFOCUS, 0)
                    cap.set(c.CAP_PROP_FOCUS, s["focus"])
            elif op == "refocus" and s["focus"] is None:
                cap.set(c.CAP_PROP_AUTOFOCUS, 0)
                cap.read()
                cap.set(c.CAP_PROP_AUTOFOCUS, 1)

    def run(self):
        fps_t, fps_n, fps = time.perf_counter(), 0, 0.0
        while True:
            with self.lock:
                s = dict(self.settings)
            self.camera_ops(s)
            t0 = time.perf_counter()
            cap = self.cam.cap
            full = self.cam.full()
            if self.cam.cap is not cap:             # neu geoeffnet: Fokus wieder einstellen
                with self.lock:
                    self.cam_ops.append("focus")
            h, w = full.shape[:2]
            crop = self.clamp_crop(s["crop"], w, h)
            vga = ws.crop_vga(full, crop)
            q = ws.quads(vga, self.a.linear)
            t1 = time.perf_counter()
            stats = {}
            dets = self.search(q, s["margin"], s["threshold"], stats)
            t2 = time.perf_counter()

            res = vga.copy()
            for dg, cx, cy, sz, sc, B in dets:
                r = sz // 2
                cv2.rectangle(res, (cx - r, cy - r), (cx + r, cy + r), (40, 40, 230), 2)
                cv2.putText(res, str(dg), (cx - r + 4, cy - r + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (40, 40, 230), 2)
            sc_ = PREVIEW_W / w
            prev = cv2.resize(full, (PREVIEW_W, round(h * sc_)), interpolation=cv2.INTER_AREA)
            if crop:
                x, y, cw, ch = crop
                cv2.rectangle(prev, (round(x * sc_), round(y * sc_)),
                              (round((x + cw) * sc_), round((y + ch) * sc_)), (40, 200, 40), 2)
            fps_n += 1
            if t2 - fps_t >= 1:
                fps, fps_t, fps_n = fps_n / (t2 - fps_t), t2, 0
            rows = sorted(dets, key=lambda d: (d[2], d[1]))
            thr = 0.6 * sorted(d[3] for d in dets)[len(dets) // 2] if dets else 0
            lines, cur = [], []
            for d in rows:          # neue Zeile: weiter als 0,6 der mittleren Kastengroesse
                if cur and d[2] - sum(e[2] for e in cur) / len(cur) > thr:   # vom Zeilenmittel
                    lines.append(cur)
                    cur = []
                cur.append(d)
            if cur:
                lines.append(cur)
            state = {
                "settings": s, "crop": crop, "size": [w, h],
                "grab_ms": round(1e3 * (t1 - t0)), "search_ms": round(1e3 * (t2 - t1)),
                "fps": round(fps, 1), "engine": self.engine, "cam_focus": self.cam.cap.get(cv2.CAP_PROP_FOCUS), "windows": stats["windows"], "run": stats["run"],
                "text": [" ".join(str(d[0]) for d in sorted(ln, key=lambda d: d[1])) for ln in lines],
                "dets": [{"digit": int(dg), "cx": int(cx), "cy": int(cy), "size": int(sz),
                          "margin": int(sc), "B": int(B)} for dg, cx, cy, sz, sc, B in dets],
            }
            full_jpg = cv2.imencode(".jpg", prev, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            result_jpg = cv2.imencode(".jpg", res, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
            with self.cond:
                self.full_jpg, self.result_jpg, self.state = full_jpg, result_jpg, state
                self.seq += 1
                self.cond.notify_all()


PAGE = r"""<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8"><title>SiliconBrain Webcam</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font:15px system-ui,sans-serif;margin:16px;background:#f4f4f2;color:#222}
 h1{font-size:19px;margin:0 0 12px}
 .row{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}
 .pane{background:#fff;border:1px solid #ddd;border-radius:6px;padding:8px}
 .pane h2{font-size:14px;margin:0 0 6px;color:#555;font-weight:600}
 #fullwrap{position:relative;display:inline-block;cursor:crosshair;user-select:none}
 #full{display:block;max-width:min(960px,92vw)}
 #sel{position:absolute;border:2px dashed #0a0;display:none;pointer-events:none}
 #result{display:block;max-width:min(640px,92vw)}
 #text{font:600 26px ui-monospace,monospace;letter-spacing:3px;margin:6px 0 10px;white-space:pre}
 table{border-collapse:collapse;font-size:13px}
 td,th{padding:2px 8px;text-align:right;border-bottom:1px solid #eee}
 label{display:block;margin:6px 0}
 input[type=range]{width:220px;vertical-align:middle}
 .muted{color:#777;font-size:13px}
 button{font:inherit;padding:3px 10px}
</style></head><body>
<h1>SiliconBrain: Ziffernsuche mit Webcam</h1>
<div class="row">
 <div class="pane"><h2>Kamera (Ausschnitt mit der Maus aufziehen)</h2>
  <div id="fullwrap"><img id="full" src="/full.mjpg" draggable="false"><div id="sel"></div></div>
  <div class="muted" id="cropinfo"></div>
 </div>
 <div class="pane"><h2>Ausschnitt 640 &times; 480 mit Treffern</h2>
  <img id="result" src="/result.mjpg">
  <div id="text"></div>
  <div class="muted" id="perf"></div>
 </div>
 <div class="pane"><h2>Einstellungen</h2>
  <label>Vorsprung (Q8.8) <input type="range" id="margin" min="0" max="2048" step="32"> <span id="marginv"></span></label>
  <label>Schwelle <input type="range" id="threshold" min="0" max="255" step="1"> <span id="thresholdv"></span></label>
  <label>Drehung <select id="rotate"><option>0</option><option>90</option><option>180</option><option>270</option></select></label>
  <label>Fokus <input type="range" id="focus" min="0" max="255" step="5"> <span id="focusv"></span></label>
  <label><input type="checkbox" id="af"> Autofokus</label>
  <button id="refocus">neu fokussieren</button>
  <button id="nocrop">ganzes Bild</button>
  <h2 style="margin-top:14px">Treffer</h2>
  <table><thead><tr><th>Ziffer</th><th>x</th><th>y</th><th>Größe</th><th>Vorsprung</th></tr></thead><tbody id="dets"></tbody></table>
 </div>
</div>
<script>
const $ = id => document.getElementById(id);
let st = null, editing = false;
async function post(s){ await fetch('/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(s)}); }
for (const k of ['margin','threshold']) {
  $(k).addEventListener('input', () => { editing = true; $(k+'v').textContent = $(k).value; });
  $(k).addEventListener('change', () => { editing = false; post({[k]: +$(k).value}); });
}
$('rotate').addEventListener('change', () => post({rotate: +$('rotate').value}));
$('nocrop').addEventListener('click', () => post({crop: null}));
$('refocus').addEventListener('click', () => post({refocus: true}));
$('af').addEventListener('change', () => post({focus: $('af').checked ? null : +$('focus').value}));
$('focus').addEventListener('input', () => { editing = true; $('focusv').textContent = $('focus').value; });
$('focus').addEventListener('change', () => { editing = false; $('af').checked = false; post({focus: +$('focus').value}); });
async function poll(){
  try {
    st = await (await fetch('/state')).json();
    const s = st.settings;
    if (!editing) for (const k of ['margin','threshold']) { $(k).value = s[k]; $(k+'v').textContent = s[k]; }
    if (document.activeElement !== $('rotate')) $('rotate').value = s.rotate;
    $('af').checked = s.focus === null;
    $('refocus').disabled = s.focus !== null;
    if (!editing) { $('focus').value = s.focus ?? st.cam_focus; $('focusv').textContent = (s.focus ?? st.cam_focus) + (s.focus === null ? ' (auto)' : ''); }
    $('text').textContent = st.text.join('\n') || '–';
    $('perf').textContent = `Bild ${st.grab_ms} ms, Suche ${st.search_ms} ms (${st.engine}), ${st.fps} Bilder/s, ` +
      `${st.run} von ${st.windows} Fenstern gerechnet, ${st.dets.length} Treffer`;
    $('cropinfo').textContent = st.crop ? `Ausschnitt ${st.crop.join(', ')} von ${st.size.join(' × ')}`
                                        : `ganzes Bild ${st.size.join(' × ')} (mittig 4:3)`;
    $('dets').innerHTML = st.dets.slice().sort((a,b)=>a.cy-b.cy||a.cx-b.cx).map(d =>
      `<tr><td>${d.digit}</td><td>${d.cx}</td><td>${d.cy}</td><td>${d.size}</td><td>${(d.margin/256).toFixed(2)}</td></tr>`).join('');
  } catch(e) {}
  setTimeout(poll, 300);
}
poll();
// Ausschnitt aufziehen, 4:3
let start = null;
const wrap = $('fullwrap'), sel = $('sel');
function pos(e){ const r = $('full').getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top, r]; }
wrap.addEventListener('mousedown', e => { const [x,y] = pos(e); start = [x,y]; sel.style.display='block';
  Object.assign(sel.style,{left:x+'px',top:y+'px',width:'0px',height:'0px'}); e.preventDefault(); });
window.addEventListener('mousemove', e => { if (!start) return; const [x,y] = pos(e);
  let w = Math.abs(x-start[0]); let h = w*3/4;
  const l = x < start[0] ? start[0]-w : start[0]; const t = y < start[1] ? start[1]-h : start[1];
  Object.assign(sel.style,{left:l+'px',top:t+'px',width:w+'px',height:h+'px'}); });
window.addEventListener('mouseup', e => { if (!start || !st) { start = null; return; }
  const [x,y,r] = pos(e); const k = st.size[0] / r.width;
  let w = Math.abs(x-start[0]); const l = x < start[0] ? start[0]-w : start[0];
  const t = y < start[1] ? start[1]-w*3/4 : start[1];
  start = null; sel.style.display = 'none';
  if (w < 10) return;
  post({crop: [Math.round(l*k), Math.round(t*k), Math.round(w*k), Math.round(w*k*3/4)]}); });
</script></body></html>
"""


def make_handler(eng):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                return self.send(200, "text/html; charset=utf-8", PAGE.encode())
            if self.path == "/state":
                with eng.lock:
                    body = json.dumps(eng.state).encode()
                return self.send(200, "application/json", body)
            if self.path in ("/full.mjpg", "/result.mjpg"):
                return self.stream(self.path == "/full.mjpg")
            self.send(404, "text/plain", b"not found")

        def do_POST(self):
            if self.path != "/settings":
                return self.send(404, "text/plain", b"not found")
            n = int(self.headers.get("Content-Length", 0))
            try:
                eng.update(json.loads(self.rfile.read(n)))
            except (ValueError, TypeError) as e:
                return self.send(400, "text/plain", str(e).encode())
            self.send(204, "text/plain", b"")

        def stream(self, full):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = -1
            try:
                while True:
                    with eng.cond:
                        eng.cond.wait_for(lambda: eng.seq != seq, timeout=5)
                        seq = eng.seq
                        jpg = eng.full_jpg if full else eng.result_jpg
                    if jpg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="0", help="Nummer (/dev/videoN) oder Teil des Namens, z. B. C925e")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--model", type=Path, default=ws.ROOT / "pytorch/search/runs/realdct8.pt")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--manual", action="store_true")
    ap.add_argument("--linear", action="store_true")
    ap.add_argument("--engine", default="auto", choices=("auto", "c", "python"))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8025)
    a = ap.parse_args()
    eng = Engine(a)
    threading.Thread(target=eng.run, daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(eng))
    srv.daemon_threads = True
    print(f"http://{a.host}:{a.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        eng.cam.close()


if __name__ == "__main__":
    main()
