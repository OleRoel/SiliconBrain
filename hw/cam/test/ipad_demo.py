#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Demo for filming: random MNIST test digits on the iPad at a fixed rate (ipad_server.py).

No measurement and no board access: the board classifies every camera frame anyway (camfeed at
boot), and the HDMI monitor shows its answer live. This only flips the iPad through digits,
placed as in the benchmark (cam_hitrate.py --mnist: scale 0.7..1.3, shift +-4 cells), or with
--multi N as numbers of N digits side by side (as cam_multi.py; needs MULTI on, the boot default).

    uv run --project pytorch python hw/cam/test/ipad_demo.py [--rate 4] [--n 200] [--multi 2]
    (the server running: make cam-ipad-server; the iPad aligned, docs/design.md, "Test bench with an iPad")

--rate is digits (or numbers) per second. The camera gives a frame every 44 ms and the HDMI
panel shows each frame's answer, so up to about 5 per second every digit is on screen for a
few frames; faster, the answer may lag the iPad by a frame or two. Ctrl-C ends the demo and
puts the iPad back to the alignment pattern.
"""

import argparse
import json
import random
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def call(base: str, path: str, body: dict | None = None, timeout: float = 30) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ipad", default="http://localhost:8765")
    p.add_argument("--csv", type=Path, default=ROOT / "data" / "mnist_test.csv")
    p.add_argument("--rate", type=float, default=4.0, help="digits (numbers) per second (default 4)")
    p.add_argument("--n", type=int, default=0, help="how many (default 0: until Ctrl-C)")
    p.add_argument("--multi", type=int, default=1, help="digits per number, 1..4 (default 1)")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    if not 1 <= args.multi <= 4:
        p.error("--multi must be 1..4")

    labels = [line.split(",", 1)[0] for line in args.csv.read_text().splitlines() if line[:1].isdigit()]
    rng = random.Random(args.seed)
    period = 1.0 / args.rate
    t_next = time.monotonic()
    shown = 0
    try:
        while args.n == 0 or shown < args.n:
            if args.multi == 1:
                i = rng.randrange(len(labels))
                want = labels[i]
                n = call(args.ipad, "/api/set", {"mnist_index": i, "dx": rng.uniform(-4, 4),
                                                 "dy": rng.uniform(-4, 4), "scale": rng.uniform(0.7, 1.3)})["id"]
            else:
                idx = [rng.randrange(len(labels)) for _ in range(args.multi)]
                want = "".join(labels[i] for i in idx)
                pitch, scale = 28 / args.multi, 1.2 / args.multi
                n = call(args.ipad, "/api/set_multi", {"digits": [
                    {"mnist_index": i, "dx": (k + 0.5) * pitch - 14 + rng.uniform(-0.5, 0.5),
                     "dy": rng.uniform(-1.5, 1.5), "scale": scale} for k, i in enumerate(idx)]})["id"]
            call(args.ipad, f"/api/wait_shown?id={n}&timeout=5", timeout=10)
            shown += 1
            print(f"{shown}: {want}", flush=True)
            t_next += period
            time.sleep(max(0.0, t_next - time.monotonic()))
            t_next = max(t_next, time.monotonic())  # no catching up after a slow image
    except KeyboardInterrupt:
        pass
    finally:
        call(args.ipad, "/api/align", {})
    print(f"{shown} shown")


if __name__ == "__main__":
    main()
