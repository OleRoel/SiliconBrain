#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Add a layer legend and a "rendered, not a photo" note to a 3D render (ImageMagick).

    python3 hw/asic/annotate_render.py <in.png> <out.png> [zscale] [--no-note]

The legend (top left) uses the colours of hw/asic/gds3d_blender.py; sizes scale
with the image width. Needs `magick` and the Inter font (falls back to the
default font if Inter is missing).
"""
import os
import subprocess
import sys

LEGEND = [
    ("met3", "#FF8C08"),
    ("met2", "#00CCA6"),
    ("met1", "#3380F2"),
    ("li1", "#7350CC"),
    ("poly", "#BF1F1A"),
    ("diffusion", "#1A7333"),
]
FONT_DIRS = ["/usr/share/fonts/rsms-inter-fonts"]


def font(name):
    for d in FONT_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return ["-font", p]
    return []


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src, dst = args[0], args[1]
    zscale = args[2] if len(args) > 2 else "2.5"
    note = "--no-note" not in sys.argv
    w, h = (int(v) for v in subprocess.check_output(
        ["magick", "identify", "-format", "%w %h", src], text=True).split())
    u = w / 1200.0                      # 1 unit at 1200 px width
    fs = 17 * u                         # legend font size
    sw = 16 * u                         # swatch size
    x0, y0, dy = 30 * u, 30 * u, 27 * u
    cmd = ["magick", src]
    # translucent panel behind the legend
    pw, ph = 150 * u, (len(LEGEND) * dy + 18 * u)
    cmd += ["-fill", "#0A0E14B0", "-stroke", "none",
            "-draw", "roundrectangle %d,%d %d,%d %d,%d" % (x0 - 12 * u, y0 - 12 * u, x0 + pw, y0 + ph - 6 * u, 8 * u, 8 * u)]
    cmd += font("Inter-Medium.ttf") + ["-pointsize", "%.1f" % fs]
    for i, (name, col) in enumerate(LEGEND):
        y = y0 + i * dy
        cmd += ["-fill", col, "-draw", "roundrectangle %d,%d %d,%d %d,%d" % (x0, y, x0 + sw, y + sw, 3 * u, 3 * u)]
        cmd += ["-fill", "#E6EAF2", "-annotate", "+%d+%d" % (x0 + sw + 10 * u, y + sw - 2 * u), name]
    if note:
        txt = "Rendered from the GDSII layout (SkyWater sky130) · not fabricated · height ×%s" % zscale
        cmd += font("Inter-Regular.ttf") + ["-pointsize", "%.1f" % (14 * u), "-fill", "#B8C0CC",
                                            "-gravity", "SouthEast", "-annotate", "+%d+%d" % (22 * u, 18 * u), txt,
                                            "-gravity", "NorthWest"]
    cmd += [dst]
    subprocess.run(cmd, check=True)
    print("wrote", dst)


if __name__ == "__main__":
    main()
