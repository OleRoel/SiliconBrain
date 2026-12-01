#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Record camera training data on the iPad test bench (docs/design.md, "Test bench with an iPad").

The iPad shows N random MNIST *training* images, each shifted by up to +-4 pixels and scaled
0.7 .. 1.3 (--seed; the hit-rate benchmark uses test images, so there is no overlap). For every
image the board runs the deployed camera pipeline (threshold, scaling, centring) and
`nncore cam watch --pixels` returns the 28x28 network input of --frames frames. Output:
    OUT              MNIST CSV format: label,p0..p783 (0 = paper .. 255 = ink), one row per frame
    OUT.meta.csv     per row: image, mnist_index, label, dx, dy, scale, frame, fabric digit, box
Both are appended; a run that stopped resumes after the last recorded image.
With --set test --seed 1 --n 1000 it records exactly the images of the hit-rate benchmark
(`cam_hitrate.py --mnist 1000`, same random sequence), so retrained networks can be scored on
real camera inputs offline.

Usage (from the repository root; needs ipad_server.py running and the page aligned):
    uv run --project pytorch python hw/cam/test/cam_record.py [--board terasic@192.168.1.100]
        [--display ipad[:host:port]] [--n 20000] [--seed 7] [--frames 1] [--threshold 64]
        [--out build/cam_data/camera_train.csv]
(`make cam-record CAM_RECORD_ARGS="--n 20000"` runs it with uv.)
"""

import argparse
import csv
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cam_hitrate import ROOT, IPad, ssh  # noqa: E402

FRAME = re.compile(r"frame (\d+): digit (\d)\s.*?(?:box (\d+)x(\d+))?$")
META = ["image", "mnist_index", "label", "dx", "dy", "scale", "frame", "fabric_digit", "box_w", "box_h"]


def items(n: int, seed: int, n_images: int, which: str = "train") -> list[dict]:
    """Same random sequence as cam_hitrate.mnist_items."""
    rng = random.Random(seed)
    out = []
    for k, idx in enumerate(rng.sample(range(n_images), n), 1):
        dx, dy = round(rng.uniform(-4, 4), 1), round(rng.uniform(-4, 4), 1)
        s = round(rng.uniform(0.7, 1.3), 2)
        out.append({"card": k, "mnist_index": idx, "dx": dx, "dy": dy, "scale": s, "set": which,
                    "variant": f"s{s:.2f}"})
    return out


def grab(board: str, frames: int, skip: int) -> list[tuple[int, int, str, str, list[str]]]:
    """(frame, fabric digit, box w, box h, 784 pixels) of `frames` frames after `skip`."""
    out = ssh(board, f"sudo ./nncore cam watch -n {frames + skip} --no-image --keep --pixels",
              timeout=30 + frames)
    rows, head = [], None
    for line in out.splitlines():
        m = FRAME.match(line)
        if m:
            head = m
        elif line.startswith("pixels:") and head:
            px = line.split()[1:]
            if len(px) == 784:
                rows.append((int(head[1]), int(head[2]), head[3] or "", head[4] or "", px))
            head = None
    return rows[skip:]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--board", default="terasic@192.168.1.100")
    ap.add_argument("--display", default="ipad", help="ipad[:host:port] (ipad_server.py)")
    ap.add_argument("--n", type=int, default=20000, help="images to show (default 20000)")
    ap.add_argument("--set", default="train", choices=("train", "test"), help="MNIST set (default train)")
    ap.add_argument("--seed", type=int, default=7, help="image choice, shift and scale (default 7)")
    ap.add_argument("--frames", type=int, default=1, help="frames recorded per image (default 1)")
    ap.add_argument("--skip", type=int, default=2, help="frames dropped after each switch (default 2)")
    ap.add_argument("--settle", type=float, default=0.3, help="seconds after the iPad shows an image")
    ap.add_argument("--threshold", type=int, default=64, help="background threshold during the run")
    ap.add_argument("--out", type=Path, default=ROOT / "build/cam_data/camera_train.csv")
    args = ap.parse_args()
    if not args.display.startswith("ipad"):
        ap.error("--display: ipad[:host:port]")

    sys.path.insert(0, str(ROOT / "pytorch" / "src"))
    from mnist_mlp.data import load_csv
    labels, _ = load_csv(ROOT / f"data/mnist_{args.set}.csv")
    todo = items(args.n, args.seed, len(labels), args.set)
    meta_path = args.out.with_suffix(".meta.csv")
    done = 0
    if meta_path.exists():
        with open(meta_path) as f:
            done = max((int(r["image"]) for r in csv.DictReader(f)), default=0)
    if done >= len(todo):
        print(f"{meta_path}: all {len(todo)} images recorded")
        return
    print(f"{len(todo)} {args.set} images (seed {args.seed}), {done} already recorded in {args.out}")

    ipad = IPad(args.display, args.settle)
    ipad.check()
    st = ssh(args.board, "sudo ./nncore cam threshold; sudo ./nncore cam center; sudo ./nncore cam scale")
    m = re.search(r"threshold (\d+):", st)
    saved = ((int(m.group(1)) if m else 0), "on" if "centring on" in st else "off",
             "on" if "scaling on" in st else "off")
    ssh(args.board, f"sudo ./nncore cam threshold {args.threshold} >/dev/null && "
                    "sudo ./nncore cam center on >/dev/null && sudo ./nncore cam scale on >/dev/null && "
                    "sudo ./nncore cam start >/dev/null")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    new_meta = not meta_path.exists()
    fd, fm = open(args.out, "a", newline=""), open(meta_path, "a", newline="")
    wd, wm = csv.writer(fd), csv.DictWriter(fm, fieldnames=META)
    if new_meta:
        wm.writeheader()
    t0, n0, skipped = time.time(), done, 0
    try:
        for it in todo[done:]:
            it["label"] = int(labels[it["mnist_index"]])
            if ipad.show(it, len(todo)) != "ok":
                skipped += 1
                continue
            for frame, digit, bw, bh, px in grab(args.board, args.frames, args.skip):
                wd.writerow([it["label"], *px])
                wm.writerow({"image": it["card"], "mnist_index": it["mnist_index"], "label": it["label"],
                             "dx": it["dx"], "dy": it["dy"], "scale": it["scale"], "frame": frame,
                             "fabric_digit": digit, "box_w": bw, "box_h": bh})
            fd.flush()
            fm.flush()
            k = it["card"] - n0
            if k % 50 == 0:
                rate = (time.time() - t0) / k
                print(f"  -- {it['card']}/{len(todo)} images, {rate:.2f} s each, "
                      f"~{(len(todo) - it['card']) * rate / 3600:.1f} h left, {skipped} skipped", flush=True)
    except KeyboardInterrupt:
        print()
    finally:
        fd.close()
        fm.close()
        try:
            ssh(args.board, f"sudo ./nncore cam threshold {saved[0]} >/dev/null && "
                            f"sudo ./nncore cam center {saved[1]} >/dev/null && "
                            f"sudo ./nncore cam scale {saved[2]} >/dev/null")
        except Exception as e:  # board gone: nothing to restore
            print(f"(could not restore the board's settings: {e})", file=sys.stderr)
    print(f"recorded: {args.out}, {meta_path} ({skipped} images skipped)")


if __name__ == "__main__":
    main()
