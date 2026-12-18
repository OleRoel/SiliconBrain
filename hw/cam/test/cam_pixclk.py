#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Measure the camera and the whole-image search at a faster sensor pixel clock.

Sets the MT9P001's PLL over I2C at run time (no new bitstream, nothing is flashed; cam_nn's own
clock is 75 MHz), for every
clock of --clocks with the same sheet in front of the camera, and records
    signal     frame rate, 640x480 geometry, lost frames, block levels
    image      noise and outlier pixels over --grabs whole frames (an outlier is far from the
               pixel's median over the grabs: a sign of bit errors on the camera cable)
    detection  found digits and false alarms over --samples searches, against --digits (compared
               as a multiset, without positions)
    search     time per search and searches per camera frame
A faster clock shortens the row, so every row collects less light: exposure rows (up to 480) and
then the analogue gain make up for it. The first clock is measured again at the end, to see
whether light or sheet changed. All sensor registers are restored at the end, also after an
error or Ctrl-C; a power cycle restores them too.

Usage (from the repository root; search running, camera and sheet must not move):
    uv run --project pytorch python hw/cam/test/cam_pixclk.py --sheet NAME --digits 7316217998065445
        [--clocks 25,37.5,50] [--samples 100] [--grabs 8] [--board terasic@192.168.1.100]
        [--out build/cam_pixclk]
Writes OUT/NAME.json and the grabs as OUT/NAME_<clock>_<n>.pgm.
--local DIR runs DIR/nncore on this machine instead of over SSH (to test the script).
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

# MT9P001 registers
PLL_CTRL, PLL_CFG1, PLL_CFG2 = 0x10, 0x11, 0x12
SHUT_HI, SHUT_LO, GAIN = 0x08, 0x09, 0x35
PLL_OFF, PLL_POWER, PLL_USE = 0x0050, 0x0051, 0x0053
CLOCKS = (25.0, 31.25, 37.5, 43.75, 50.0, 75.0)               # PIXCLK in MHz
MAX_ROWS = 480                     # a longer exposure would lower the frame rate
OUTLIER = 40                       # of 1023, and at least 8 sigma
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ControlMaster=auto", "-o", "ControlPersist=120",
            "-o", f"ControlPath={tempfile.gettempdir()}/cam_pixclk-%C"]


class Board:
    def __init__(self, host, local):
        self.host, self.local = host, local
        self.nn = "./nncore" if local else "sudo ./nncore"

    def run(self, cmd, timeout=180, binary=False):
        if self.local:
            argv, cwd = ["sh", "-c", cmd], self.local
        else:
            argv, cwd = ["ssh", *SSH_OPTS, self.host, f"cd nncore && {cmd}"], None
        r = subprocess.run(argv, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
        if r.returncode:
            raise RuntimeError(f"'{cmd}' failed ({r.returncode}): {(r.stderr or r.stdout).decode().strip()}")
        return r.stdout if binary else r.stdout.decode()

    def reg(self, addr, val=None):
        out = self.run(f"{self.nn} cam reg {addr}" + ("" if val is None else f" {val}"))
        got = int(re.search(r"= 0x([0-9a-fA-F]+)", out).group(1), 16)
        if val is not None and got != val:
            raise RuntimeError(f"sensor register 0x{addr:02x}: wrote 0x{val:04x}, read 0x{got:04x}")
        return got


def gain_code(g):
    """Global gain register for g (1 .. 8), and the gain it gives."""
    if g <= 4:
        n = max(8, min(32, round(g * 8)))
        return n, n / 8
    n = min(32, round(g * 4))                          # analogue multiplier 2x (bit 6)
    return 0x40 | n, n / 4


def gain_value(code):
    return (code & 0x3F) / 8 * (2 if code & 0x40 else 1) * (1 + ((code >> 8) & 0x7F) / 8)


def set_pll(b, ctrl, cfg1, cfg2):
    """PLL registers: bypass first, set, lock, then use (or power down)."""
    b.reg(PLL_CTRL, PLL_POWER)
    b.reg(PLL_CFG1, cfg1)
    b.reg(PLL_CFG2, cfg2)
    time.sleep(0.01)                                   # lock time: 1 ms
    b.reg(PLL_CTRL, ctrl)


def pll(clock, xclk):
    """(M, N, P1) for PIXCLK = XCLKIN / N * M / P1 (MHz), None without the PLL: XCLKIN / N
    at most 13.5, VCO = XCLKIN / N * M within 180 .. 360."""
    if clock == xclk:
        return None
    for p1 in range(1, 129):
        m = clock * p1 * 2 / xclk
        if m == int(m) and 16 <= m <= 255 and 180 <= clock * p1 <= 360:
            return int(m), 2, p1
    raise RuntimeError(f"no PLL setting for {clock} MHz from {xclk} MHz")


def pixclk(base):
    """Pixel clock in MHz of the starting point."""
    if not base["pll"] & 2:
        return base["xclk"]
    return base["xclk"] / ((base["cfg1"] & 0x3F) + 1) * (base["cfg1"] >> 8) / ((base["cfg2"] & 0x1F) + 1)


def set_clock(b, clock, base):
    """Pixel clock, then exposure and gain for the light of the starting point."""
    if pll(clock, base["xclk"]):
        m, n, p1 = pll(clock, base["xclk"])
        set_pll(b, PLL_USE, m << 8 | (n - 1), p1 - 1)
    else:
        set_pll(b, PLL_OFF, base["cfg1"], base["cfg2"])
    f = clock / pixclk(base)
    rows, code = base["rows"], base["gain"]
    g = gain_value(code)
    if f != 1:
        rows = max(1, min(MAX_ROWS, round(base["rows"] * f)))
        code, g = gain_code(gain_value(base["gain"]) * base["rows"] * f / rows)
    b.reg(SHUT_HI, rows >> 16)
    b.reg(SHUT_LO, rows & 0xFFFF)
    b.reg(GAIN, code)
    light = rows / f * g / (base["rows"] * gain_value(base["gain"]))
    return {"rows": rows, "gain_reg": code, "gain": g, "brightness": light}


def restore(b, base):
    set_pll(b, base["pll"], base["cfg1"], base["cfg2"])
    b.reg(SHUT_HI, base["rows"] >> 16)
    b.reg(SHUT_LO, base["rows"] & 0xFFFF)
    b.reg(GAIN, base["gain"])


def parse_status(txt):
    f = re.search(r"frames\s*: (\d+) x (\d+).*?([\d.]+) fps, (\d+) seen, (\d+) complete", txt)
    lv = re.search(r"mean (\d+) \.\. (\d+) of 4095", txt)
    return {"geom": [int(f[1]), int(f[2])], "fps": float(f[3]), "seen": int(f[4]), "good": int(f[5]),
            "black": int(lv[1]), "white": int(lv[2])}


def parse_searches(txt):
    """Distinct searches: [(seq, windows, ms, 'digits')]."""
    if "MISMATCH" in txt:
        raise RuntimeError("the core on the board is not a search network")
    out = {}
    for part in re.split(r"(?m)^(?=search \d+:)", txt)[1:]:
        h = re.match(r"search (\d+): (\d+) windows through the network in ([\d.]+) ms", part)
        out[int(h[1])] = (int(h[2]), float(h[3]), "".join(re.findall(r"digit (\d) at", part)))
    return [(s, *v) for s, v in sorted(out.items())]


def read_pgm(data):
    m = re.match(rb"P5\s+(\d+)\s+(\d+)\s+1023\s", data)
    w, h = int(m[1]), int(m[2])
    return np.frombuffer(data, ">u2", offset=m.end(), count=w * h).reshape(h, w).astype(np.int32)


def image_stats(frames):
    f = np.stack(frames)
    med = np.median(f, axis=0)
    paper = med > np.percentile(med, 50)               # the brighter half: the sheet
    noise = float(np.sqrt(f.var(axis=0, ddof=1)[paper].mean()))
    limit = max(OUTLIER, 8 * float(np.median(f.std(axis=0, ddof=1))))
    return {"paper": float(med[paper].mean()), "noise": noise,
            "noise_rel": noise / max(1.0, float(med[paper].mean())),
            "outliers_per_frame": float((np.abs(f - med) > limit).sum() / len(frames))}


def measure(b, clock, base, a, tag):
    r = {"clock": clock, **set_clock(b, clock, base)}
    time.sleep(1.5)                                    # exposure and stretch settle
    nn = b.nn
    # counters before and after the searches, with the board's own clock
    txt = b.run(f"date +%s.%N; {nn} cam status; {nn} cam search; echo @@; "
                f"i=0; while [ $i -lt {a.samples} ]; do {nn} cam search; sleep 0.05; i=$((i+1)); done; "
                f"echo @@; date +%s.%N; {nn} cam status; {nn} cam search", timeout=60 + 2 * a.samples)
    first, loop, last = txt.split("@@\n")
    dt = float(last.split("\n", 1)[0]) - float(first.split("\n", 1)[0])
    s0, s1 = parse_status(first), parse_status(last)
    q0, q1 = parse_searches(first), parse_searches(last)
    se = parse_searches(loop)
    if not (q0 and q1 and se):
        raise RuntimeError("no finished search: 'nncore cam search on' first")
    seen, good = (s1["seen"] - s0["seen"]) % 65536, (s1["good"] - s0["good"]) % 65536
    r.update(fps_expected=22.7 * clock / 25, fps=seen / dt, geom=s1["geom"], frames=seen,
             bad_frames=max(0, seen - good), black=s1["black"], white=s1["white"],
             searches=len(se), searches_per_frame=(q1[0][0] - q0[0][0]) / max(1, seen),
             windows=float(np.mean([s[1] for s in se])), search_ms=float(np.mean([s[2] for s in se])),
             search_ms_max=max(s[2] for s in se))
    want = Counter(a.digits)
    hits = [sum((want & Counter(s[3])).values()) for s in se]
    r.update(hits=float(np.mean(hits)), hits_min=min(hits), digits=len(a.digits),
             false_alarms=float(np.mean([len(s[3]) - h for s, h in zip(se, hits)])),
             read=Counter("".join(sorted(s[3])) for s in se).most_common(3))
    frames = []
    for k in range(a.grabs):
        data = b.run(f"{nn} cam grab /tmp/cam_pixclk.pgm >&2 && cat /tmp/cam_pixclk.pgm", binary=True)
        (a.out / f"{a.sheet}_{tag}_{k}.pgm").write_bytes(data)
        frames.append(read_pgm(data))
    r.update(image_stats(frames))
    return r


def table(rows):
    print(f"\n{'MHz':>6} {'fps':>5} {'bad':>4} {'white':>5} {'gain':>5} {'noise':>6} {'outl.':>6} "
          f"{'found':>11} {'min':>4} {'false':>6} {'ms':>5} {'max':>5} {'search/frame':>12}")
    for r in rows:
        if "error" in r:
            print(f"{r['clock']:>6g}  FAILED: {r['error']}")
            continue
        print(f"{r['clock']:>6g} {r['fps']:>5.1f} {r['bad_frames']:>4} {r['white']:>5} {r['gain']:>5.2f} "
              f"{100 * r['noise_rel']:>5.2f}% {r['outliers_per_frame']:>6.1f} "
              f"{r['hits']:>5.2f} / {r['digits']:<3} {r['hits_min']:>4} {r['false_alarms']:>6.2f} "
              f"{r['search_ms']:>5.1f} {r['search_ms_max']:>5.1f} {r['searches_per_frame']:>12.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", required=True, help="name for the result files")
    ap.add_argument("--digits", required=True, help="all digits on the sheet, any order ('' = none)")
    ap.add_argument("--clocks", default="25,37.5,50", help=f"MHz, of {', '.join(f'{c:g}' for c in CLOCKS)}")
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--grabs", type=int, default=8)
    ap.add_argument("--board", default="terasic@192.168.1.100")
    ap.add_argument("--local", help="directory with an nncore to run on this machine")
    ap.add_argument("--out", type=Path, default=Path("build/cam_pixclk"))
    a = ap.parse_args()
    clocks = [float(c) for c in a.clocks.split(",")]
    if any(c not in CLOCKS for c in clocks):
        ap.error(f"clocks: {', '.join(f'{c:g}' for c in CLOCKS)}")
    if not re.fullmatch(r"[\w-]+", a.sheet) or not re.fullmatch(r"\d*", a.digits):
        ap.error("--sheet: letters, digits, _ and -; --digits: only digits")
    if a.samples < 1 or a.grabs < 3:
        ap.error("--samples at least 1, --grabs at least 3")
    a.out.mkdir(parents=True, exist_ok=True)
    b = Board(a.board, a.local)

    base = {"pll": b.reg(PLL_CTRL), "cfg1": b.reg(PLL_CFG1), "cfg2": b.reg(PLL_CFG2),
            "rows": b.reg(SHUT_HI) << 16 | b.reg(SHUT_LO), "gain": b.reg(GAIN)}
    print("start:", ", ".join(f"{k} 0x{v:04x}" for k, v in base.items()))
    m = re.search(r"XCLKIN ([\d.]+)", b.run(f"{b.nn} cam status"))
    base["xclk"] = float(m[1]) if m else 25.0           # 20 with a 120 MHz system clock
    rows = []
    try:
        for i, c in enumerate(clocks + clocks[:1]):
            print(f"{c:g} MHz ...", flush=True)
            try:
                rows.append(measure(b, c, base, a, f"{c:g}" + ("_again" if i == len(clocks) else "")))
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                rows.append({"clock": c, "error": str(e)})
    finally:
        restore(b, base)
        print("sensor registers restored")
        (a.out / f"{a.sheet}.json").write_text(json.dumps(
            {"sheet": a.sheet, "digits": a.digits, "start": base, "results": rows}, indent=1) + "\n")
    table(rows)
    print(f"\n{a.out / (a.sheet + '.json')}")
    return 1 if any("error" in r for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
