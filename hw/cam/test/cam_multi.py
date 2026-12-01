#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Several digits side by side on the iPad bench (CTRL.MULTI, cam_nn_feeder step 2e).

Shows numbers of N random MNIST test digits next to each other on the iPad (ipad_server.py,
/api/set_multi), reads them on the board with 'nncore cam watch' (MULTI on) and compares the
number read (majority of the frames) with the labels.

    uv run --project pytorch python hw/cam/test/cam_multi.py --digits 2 --n 200 --out build/cam_cards/multi2.csv
    (the iPad aligned as for cam_hitrate.py; docs/design.md, "Test bench with an iPad")

Layout of a number of N digits: digit k centred at x = (k + 1/2) * 28/N - 14 cells (plus a
jitter of +-0.5), scale --scale (default 0.6 for 2 digits: about 12 cells wide each, so an
empty column stays between them), dy +-1.5.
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
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ControlMaster=auto", "-o", "ControlPersist=120",
            "-o", f"ControlPath={tempfile.gettempdir()}/cam_multi-%C"]
LINE = re.compile(r"frame (\d+): digit (\d)\s.*?digits ([0-9?-]+)")


def ssh(board: str, cmd: str, timeout: float = 60) -> str:
    r = subprocess.run(["ssh", *SSH_OPTS, board, f"cd nncore && {cmd}"],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    return r.stdout + r.stderr


def call(base: str, path: str, body: dict | None = None, timeout: float = 30) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--board", default="terasic@192.168.1.100")
    p.add_argument("--ipad", default="http://localhost:8765")
    p.add_argument("--csv", type=Path, default=ROOT / "data" / "mnist_test.csv")
    p.add_argument("--digits", type=int, default=2, help="digits per number (2..4)")
    p.add_argument("--n", type=int, default=200, help="numbers")
    p.add_argument("--scale", type=float, help="digit scale (default 1.2 / digits)")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--frames", type=int, default=5)
    p.add_argument("--out", type=Path, default=ROOT / "build" / "cam_cards" / "multi.csv")
    args = p.parse_args()
    if not 2 <= args.digits <= 4:
        sys.exit("--digits must be 2..4")
    scale = args.scale or 1.2 / args.digits

    labels = [int(line.split(",", 1)[0]) for line in args.csv.read_text().splitlines() if line[:1].isdigit()]
    rng = random.Random(args.seed)
    pitch = 28 / args.digits

    prev = ssh(args.board, "sudo ./nncore cam multi")
    ssh(args.board, "sudo ./nncore cam multi on >/dev/null")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    per_digit = [0, 0]
    t0 = time.time()
    try:
        with args.out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["trial", "indices", "labels", "read", "frames", "exact", "count_ok", "digits_ok"])
            for t in range(args.n):
                idx = [rng.randrange(len(labels)) for _ in range(args.digits)]
                want = "".join(str(labels[i]) for i in idx)
                digits = [{"mnist_index": i, "dx": (k + 0.5) * pitch - 14 + rng.uniform(-0.5, 0.5),
                           "dy": rng.uniform(-1.5, 1.5), "scale": scale} for k, i in enumerate(idx)]
                n = call(args.ipad, "/api/set_multi", {"digits": digits})["id"]
                call(args.ipad, f"/api/wait_shown?id={n}&timeout=15")
                out = ssh(args.board, f"sudo ./nncore cam watch -n {args.frames + 2} --no-image --keep",
                          timeout=30 + args.frames)
                reads = [m.group(3) for m in LINE.finditer(out)][2:]
                read = Counter(reads).most_common(1)[0][0] if reads else ""
                ok_digits = sum(a == b for a, b in zip(read, want)) if len(read) == len(want) else 0
                stats["exact"] += read == want
                stats["count_ok"] += len(read) == len(want)
                per_digit[0] += ok_digits
                per_digit[1] += len(want)
                w.writerow([t, " ".join(map(str, idx)), want, read, " ".join(reads), int(read == want),
                            int(len(read) == len(want)), ok_digits])
                f.flush()
                print(f"{t + 1}/{args.n}: {want} -> {read or '(none)'} {'ok' if read == want else ''}")
                if (t + 1) % 20 == 0:
                    rate = (time.time() - t0) / (t + 1)
                    print(f"  -- exact {stats['exact']}/{t + 1}, ~{(args.n - t - 1) * rate / 60:.0f} min left")
    finally:
        if "multi off" in prev:
            ssh(args.board, "sudo ./nncore cam multi off >/dev/null")
    n = args.n
    print(f"\n{args.digits} digits, {n} numbers: exact {stats['exact']}/{n} = {100 * stats['exact'] / n:.1f} %, "
          f"right count {stats['count_ok']}/{n}, digits right {per_digit[0]}/{per_digit[1]} = "
          f"{100 * per_digit[0] / per_digit[1]:.1f} %")
    print(f"results: {args.out}")


if __name__ == "__main__":
    main()
