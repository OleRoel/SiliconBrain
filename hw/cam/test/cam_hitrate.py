#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Measure the camera's hit rate per test image: centring off / on / scaled.

For every test image it records frames over SSH with `nncore cam watch --no-image`, for every
mode of --modes and background threshold of --thresholds, so an image is placed once for all
settings:
    off   fabric centring off          on    fabric centring on
    soft  fabric centring off, `cam watch --soft-scale`: the image is scaled to MNIST size,
          centred and classified on the board's CPU (CPU model of the scaler)
    scale fabric scaling + centring on (in the FPGA, CTRL.SCALE; same model as soft)
Results go to a CSV (appended, so a run can be resumed with --start); the summary puts the hit
rates next to the digital prediction of make_cards.py's pipeline model.

Test images (--display):
    cards   printed cards of cards.csv (make_cards.py), interactive: you put each card in the
            green network window. Keys: Enter = measure, s = skip, r = redo last, q = quit.
    ipad[:host:port]   the iPad test bench (ipad_server.py, docs/design.md, "Test bench with an iPad") shows the
            images, no input needed: the 70 card variants of cards.csv, or with --mnist N
            N random MNIST test images, shifted by up to +-4 pixels and scaled 0.7 .. 1.3
            (--seed). The digital prediction is computed per image (numpy: run with uv).

Usage (from the repository root, in your own terminal):
    uv run --project pytorch python hw/cam/test/cam_hitrate.py [--board terasic@192.168.1.100]
        [--display cards | ipad[:host:port]] [--mnist N] [--seed S] [--frames F]
        [--cards build/cam_cards/cards.csv] [--out build/cam_cards/results.csv]
        [--start N] [--only centre,left4,...] [--thresholds 0,64] [--modes off,on,soft,scale]
    ... --summary     # summary of an existing results CSV
(`make cam-hitrate CAM_RESULTS=... HITRATE_ARGS="..."` runs it with uv.)
Needs SSH access to the board (key, passwordless sudo). The board's centring, scaling and
threshold are restored at the end.
"""

import argparse
import csv
import json
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODES = ("off", "on", "soft", "scale")
SCALED = ("soft", "scale")       # modes whose digital model scales (make_cards: pred_soft)
# the "shift dx,dy" part is only printed while centring or scaling is on
LINE = re.compile(r"frame (\d+): digit (\d)\s+scores ((?:-?\d+\.\d+\s*){10})(?:\s*shift ([+-]\d+),([+-]\d+))?")
FIELDS = ["card", "label", "variant", "mode", "threshold", "frames", "hits", "hit_rate", "top", "margin_mean",
          "shift_mean", "pred_digital", "source", "mnist_index", "dx", "dy", "scale", "nodigit", "unsure"]
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ControlMaster=auto", "-o", "ControlPersist=120",
            "-o", f"ControlPath={tempfile.gettempdir()}/cam_hitrate-%C"]


def ssh(board: str, cmd: str, timeout: float = 60) -> str:
    r = subprocess.run(["ssh", *SSH_OPTS, board, f"cd nncore && {cmd}"],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"ssh failed ({r.returncode}): {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout


def measure(board: str, mode: str, threshold: int, frames: int, skip: int = 2):
    """Set centring, scaling and threshold, record frames (the first `skip` may predate the switch)."""
    center, scale, extra = {"off": ("off", "off", ""), "on": ("on", "off", ""),
                            "soft": ("off", "off", " --soft-scale"), "scale": ("on", "on", "")}[mode]
    out = ssh(board, f"sudo ./nncore cam threshold {threshold} >/dev/null && "
                     f"sudo ./nncore cam center {center} >/dev/null && "
                     f"sudo ./nncore cam scale {scale} >/dev/null && "
                     f"sudo ./nncore cam watch -n {frames + skip} --no-image --keep{extra}",
              timeout=30 + frames)
    # rows: (digit, margin, dx, dy, no digit, unsure); the flags follow the shift on the line
    rows = []
    for line in out.splitlines():
        m = LINE.search(line)
        if not m:
            continue
        scores = [float(s) for s in m.group(3).split()]
        top2 = sorted(scores)[-2:]
        rows.append((int(m.group(2)), top2[1] - top2[0], int(m.group(4) or 0), int(m.group(5) or 0),
                     " no-digit" in line, " unsure" in line))
    return rows[skip:]


def board_settings(board: str) -> tuple[int, str, str]:
    """Current threshold, centring and scaling, to restore them after the run."""
    out = ssh(board, "sudo ./nncore cam threshold; sudo ./nncore cam center; sudo ./nncore cam scale")
    m = re.search(r"threshold (\d+):", out)
    return ((int(m.group(1)) if m else 0), ("on" if "centring on" in out else "off"),
            ("on" if "scaling on" in out else "off"))


# ---- test images ---------------------------------------------------------------------------

def scale_bucket(s: float) -> str:
    lo = min(int((s - 0.7) / 0.1 + 1e-9), 5) * 0.1 + 0.7
    return f"s{lo:.1f}-{lo + 0.1:.1f}"


def card_items(cards: dict[int, dict]) -> list[dict]:
    return [{"card": n, "label": c["label"], "variant": c["variant"], "source": "card",
             "mnist_index": int(c["mnist_index"]), "dx": float(c["dx"]), "dy": float(c["dy"]),
             "scale": float(c["scale"]),
             "pred": {m: c.get("pred_soft" if m in SCALED else f"pred_{m}") or c["pred_on"]
                      for m in MODES}}  # pred_soft: newer cards.csv
            for n, c in sorted(cards.items())]


def mnist_items(n: int, seed: int, n_images: int = 10000) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for k, idx in enumerate(rng.sample(range(n_images), n), 1):
        dx, dy = round(rng.uniform(-4, 4), 1), round(rng.uniform(-4, 4), 1)
        s = round(rng.uniform(0.7, 1.3), 2)
        items.append({"card": k, "label": None, "variant": scale_bucket(s), "source": "mnist",
                      "mnist_index": idx, "dx": dx, "dy": dy, "scale": s, "pred": None})
    return items


def predict_items(items: list[dict], modes: list[str], thresholds: list[int]):
    """Digital prediction per image, mode and threshold (make_cards.py's pipeline model)."""
    sys.path.insert(0, str(ROOT / "pytorch" / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from make_cards import GRID, camera_inputs, predict, render
        from mnist_mlp.data import load_csv
        from mnist_mlp.qnet2onnx import read_qnet
    except ImportError as e:
        sys.exit(f"{e}: --display ipad needs numpy, run with 'uv run --project pytorch python ...'")
    frac, layers = read_qnet(ROOT / "nn/generated/network.qnet")
    labels, pixels = load_csv(ROOT / "data/mnist_test.csv")
    t = time.time()
    for it in items:
        it["label"] = str(int(labels[it["mnist_index"]]))
        card = render(pixels[it["mnist_index"]].reshape(GRID, GRID) / 255.0, it["dx"], it["dy"], it["scale"])
        it["pred"] = {}
        for thr in thresholds:
            for m in modes:
                q, _, _ = camera_inputs(card, m != "off", thr, m in SCALED)
                it["pred"][(m, thr)] = str(predict(layers, frac, q)[0])
    print(f"digital prediction for {len(items)} images in {time.time() - t:.1f} s")


# ---- displays ------------------------------------------------------------------------------

class PaperCards:
    """You hold the printed card under the camera."""

    def show(self, it: dict, n_total: int) -> str:
        ans = input(f"\ncard {it['card']}/{n_total}: digit {it['label']}, {it['variant']} "
                    f"-> line it up with the green window, Enter (s skip, r redo last, q quit): ")
        return {"q": "quit", "s": "skip", "r": "redo"}.get(ans.strip().lower(), "ok")


class IPad:
    """ipad_server.py shows the image; wait until the page reports it on screen."""

    def __init__(self, spec: str, settle: float):
        parts = spec.split(":")
        host = parts[1] if len(parts) > 1 and parts[1] else "127.0.0.1"
        port = parts[2] if len(parts) > 2 else "8765"
        self.base = f"http://{host}:{port}"
        self.settle = settle

    def call(self, path: str, body: dict | None = None, timeout: float = 15) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method="POST" if data else "GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def check(self):
        try:
            s = self.call("/api/state")
        except (urllib.error.URLError, OSError) as e:
            sys.exit(f"no iPad server at {self.base} ({e}): start 'make cam-ipad-server'")
        if s["shown"] < s["current"]:
            print(f"warning: the iPad has not shown the server's current image yet "
                  f"(is the page open at http://<laptop>:{self.base.rsplit(':', 1)[1]}/ ?)")

    def show(self, it: dict, n_total: int) -> str:
        for attempt in (1, 2):
            n = self.call("/api/set", {"mnist_index": it["mnist_index"], "dx": it["dx"],
                                       "dy": it["dy"], "scale": it["scale"],
                                       "set": it.get("set", "test")})["id"]
            if self.call(f"/api/wait_shown?id={n}&timeout=5", timeout=10)["shown"]:
                time.sleep(self.settle)
                print(f"\nimage {it['card']}/{n_total}: digit {it['label']}, {it['variant']}, "
                      f"MNIST #{it['mnist_index']}, shift {it['dx']:+.1f},{it['dy']:+.1f}, scale {it['scale']:.2f}")
                return "ok"
            print(f"image {it['card']}: not shown on the iPad (attempt {attempt})", file=sys.stderr)
        return "skip"


# ---- summary -------------------------------------------------------------------------------

def summarize(rows: list[dict]):
    by = defaultdict(lambda: {"frames": 0, "hits": 0, "cards": 0, "cards_ok": 0, "digital": 0})
    thresholds = sorted({int(r.get("threshold") or 0) for r in rows})
    last = {}
    for r in rows:  # a card measured twice: the last run counts
        last[(r["card"], r["mode"], r.get("threshold") or "0")] = r
    for r in last.values():
        t = int(r.get("threshold") or 0)  # results from before --thresholds: 0
        for key in ((r["variant"], r["mode"], t), ("all", r["mode"], t)):
            b = by[key]
            b["frames"] += int(r["frames"])
            b["hits"] += int(r["hits"])
            b["cards"] += 1
            b["cards_ok"] += Counter(r["top"].split()).most_common(1)[0][0] == r["label"] if r["top"] else 0
            b["digital"] += r["pred_digital"] == r["label"]
    variants = sorted({v for v, *_ in by}, key=lambda v: (v == "all", v))
    print(f"\n{'variant':10s} {'mode':4s} {'thr':>3s} {'images':>6s} {'frame hits':>11s} "
          f"{'correct (majority)':>19s} {'digital':>8s}")
    for v in variants:
        for mode in MODES:
            for t in thresholds:
                b = by.get((v, mode, t))
                if not b:
                    continue
                rate = 100.0 * b["hits"] / b["frames"] if b["frames"] else 0.0
                print(f"{v:10s} {mode:4s} {t:3d} {b['cards']:6d} {rate:10.1f}% {b['cards_ok']:9d}/{b['cards']:<9d} "
                      f"{b['digital']:3d}/{b['cards']:<4d}")
    if len(last) < len(rows):
        print(f"({len(rows) - len(last)} repeated measurements: the last one per image counts)")


# ---- main ----------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--board", default="terasic@192.168.1.100")
    ap.add_argument("--display", default="cards", help="cards (printed, default) or ipad[:host:port]")
    ap.add_argument("--mnist", type=int, default=0, help="with --display ipad: N random MNIST test images")
    ap.add_argument("--seed", type=int, default=1, help="random images of --mnist (default 1)")
    ap.add_argument("--frames", type=int, default=0, help="frames per setting (default 20 cards, 5 iPad)")
    ap.add_argument("--settle", type=float, default=0.3, help="iPad: seconds after the image is shown")
    ap.add_argument("--cards", type=Path, default=ROOT / "build/cam_cards/cards.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "build/cam_cards/results.csv")
    ap.add_argument("--start", type=int, default=1, help="first card / image number")
    ap.add_argument("--only", default="", help="comma-separated variants to measure")
    ap.add_argument("--summary", action="store_true", help="only print the summary of --out")
    ap.add_argument("--thresholds", default="0",
                    help="comma-separated background thresholds (0..255) measured per image, default 0")
    ap.add_argument("--modes", default="off,on",
                    help="comma-separated: off, on (fabric centring), soft (--soft-scale), "
                         "scale (fabric scaling + centring), default off,on")
    args = ap.parse_args()
    modes = [m for m in args.modes.split(",") if m.strip()]
    if not modes or any(m not in MODES for m in modes):
        ap.error("--modes: off, on, soft, scale")
    thresholds = [int(t) for t in args.thresholds.split(",") if t.strip()]
    if not thresholds or any(t < 0 or t > 255 for t in thresholds):
        ap.error("--thresholds: values 0..255")
    ipad = args.display.startswith("ipad")
    if not ipad and args.display != "cards":
        ap.error("--display: cards or ipad[:host:port]")
    if args.mnist and not ipad:
        ap.error("--mnist needs --display ipad")

    if args.summary:
        with open(args.out) as f:
            summarize(list(csv.DictReader(f)))
        return

    if args.mnist:
        items = mnist_items(args.mnist, args.seed)
    else:
        with open(args.cards) as f:
            items = card_items({int(r["card"]): r for r in csv.DictReader(f)})
    only = set(filter(None, args.only.split(",")))
    n_total = len(items)
    items = [it for it in items if it["card"] >= args.start and (not only or it["variant"] in only)]
    if ipad:
        predict_items(items, modes, thresholds)
        display = IPad(args.display, args.settle)
        display.check()
    else:
        for it in items:  # cards.csv: one prediction per mode, made for its threshold
            it["pred"] = {(m, t): it["pred"][m] for m in modes for t in thresholds}
        display = PaperCards()
    frames = args.frames or (5 if ipad else 20)

    print(ssh(args.board, "sudo ./nncore cam status | grep -E 'feed|centring|scaling|threshold|frames'").rstrip())
    saved_thr, saved_center, saved_scale = board_settings(args.board)
    new = not args.out.exists()
    if not new:
        with open(args.out) as fr:
            head = fr.readline().strip().split(",")
        if head != FIELDS:
            sys.exit(f"{args.out} has other columns (an older version of this tool): use another --out")
    f = open(args.out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    t0 = time.time()
    i = 0
    try:
        while i < len(items):
            it = items[i]
            ans = display.show(it, n_total)
            if ans == "quit":
                break
            if ans == "skip":
                i += 1
                continue
            if ans == "redo":
                i = max(i - 1, 0)
                continue
            for mode, thr in [(m, t) for t in thresholds for m in modes]:
                rows = measure(args.board, mode, thr, frames)
                hits = sum(str(r[0]) == it["label"] for r in rows)
                top = Counter(str(r[0]) for r in rows)
                rec = {
                    "card": it["card"], "label": it["label"], "variant": it["variant"], "mode": mode,
                    "threshold": thr, "frames": len(rows), "hits": hits,
                    "hit_rate": round(hits / len(rows), 3) if rows else 0,
                    "top": " ".join(d for d, _ in top.most_common()),
                    "margin_mean": round(sum(r[1] for r in rows) / len(rows), 2) if rows else "",
                    "shift_mean": (f"{sum(r[2] for r in rows) / len(rows):+.1f},"
                                   f"{sum(r[3] for r in rows) / len(rows):+.1f}") if rows else "",
                    "pred_digital": it["pred"][(mode, thr)],
                    "source": it["source"], "mnist_index": it["mnist_index"],
                    "dx": it["dx"], "dy": it["dy"], "scale": it["scale"],
                    "nodigit": sum(r[4] for r in rows), "unsure": sum(r[5] for r in rows),
                }
                w.writerow(rec)
                f.flush()
                flags = "".join(f", {k} {rec[k]}" for k in ("nodigit", "unsure") if rec[k])
                print(f"  {mode:4s} threshold {thr:3d}: {hits}/{len(rows)} correct, seen {dict(top)}, "
                      f"margin {rec['margin_mean']}, shift {rec['shift_mean']}{flags} (digital: {rec['pred_digital']})")
            i += 1
            if ipad and i % 10 == 0:
                rate = (time.time() - t0) / i
                print(f"  -- {i}/{len(items)} images, {rate:.1f} s each, ~{(len(items) - i) * rate / 60:.0f} min left")
    except KeyboardInterrupt:
        print()
    finally:
        f.close()
        try:
            ssh(args.board, f"sudo ./nncore cam threshold {saved_thr} >/dev/null && "
                            f"sudo ./nncore cam center {saved_center} >/dev/null && "
                            f"sudo ./nncore cam scale {saved_scale} >/dev/null")
        except Exception as e:  # board gone: nothing to restore
            print(f"(could not restore the board's settings: {e})", file=sys.stderr)
    with open(args.out) as fr:
        summarize(list(csv.DictReader(fr)))
    print(f"\nresults: {args.out} (board restored: centring {saved_center}, scaling {saved_scale}, "
          f"threshold {saved_thr})")


if __name__ == "__main__":
    main()
