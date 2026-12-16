#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""The digit search in C (libsearch.so) against hw_model.py: levels, every window's argmax and
margin, and the detections, on every real grab (pytorch/search/grabs) at several margins, and on
synthetic scenes. Exit status 1 on any difference.

    cd SiliconBrain/pytorch
    uv run --no-sync python ../sw/webcam/check_c.py search/runs/realdct8.pt [--scenes 20]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

import csearch
import webcam_search as ws
import hw_model
import search_lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--scenes", type=int, default=20)
    ap.add_argument("--margins", default="0,384,640")
    a = ap.parse_args()
    qops, forward = ws.load_net(a.model)
    cs = csearch.CSearch()
    print(f"libsearch: net 0x{cs.net_hash:08x}, {'OpenMP' if cs.parallel else 'one thread'}")
    margins = [int(m) for m in a.margins.split(",")]

    frames = [(p.relative_to(ws.ROOT / "pytorch/search/grabs"), ws.read_pgm(p))
              for p in sorted((ws.ROOT / "pytorch/search/grabs").rglob("*.pgm"))]
    rng = np.random.default_rng(7)
    from mnist_mlp.data import DATA_DIR, load_csv
    y, p = load_csv(DATA_DIR / "mnist_test.csv")
    for s in range(a.scenes):
        img, _ = search_lib.make_scene(rng, y, p, s % 5)
        frames.append((f"scene {s}", hw_model.quads_from_image(img)))

    bad = 0
    t_py = t_c = 0.0
    for name, q in frames:
        for m in margins:
            tp, tc = [], []
            t0 = time.perf_counter()
            dp = hw_model.search(q, qops, forward, margin=m, trace=tp)
            t1 = time.perf_counter()
            dc = cs.search(q, margin=m, trace=tc)
            t2 = time.perf_counter()
            t_py += t1 - t0
            t_c += t2 - t1
            dp = [tuple(int(v) for v in d) for d in dp]
            lv_ok = all(np.array_equal(cs.level(li), hw_model.level(q, B))
                        for li, B in enumerate(csearch.LEVEL_B))
            ok = dp == dc and tp == tc and lv_ok
            if not ok:
                bad += 1
                print(f"{name} margin {m}: DIFFERENT (dets {dp == dc}, trace {tp == tc}, levels {lv_ok})")
        print(f"{name}: {len(dc)} detections at margin {margins[-1]}, {cs.stats.run} windows", flush=True)
    n = len(frames) * len(margins)
    print(f"{n - bad}/{n} searches identical ({len(frames)} frames x {len(margins)} margins); "
          f"Python {1e3 * t_py / n:.0f} ms, C {1e3 * t_c / n:.1f} ms per search")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
