#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Overlays, fades, square crop and encoding for the frames of hw/asic/gds3d_anim.py.

    python3 hw/asic/anim_post.py <frames dir> <out base> [wide|square] [--prores] [--stills t1,t2,...]

Writes <out base>.mp4 (H.264, openh264) and with --prores <out base>.mov (ProRes 422 HQ);
--stills also saves the composited frames at those times (s) as <out base>_t<t>.png.
Timeline (24 fps; the scene as in gds3d_anim.py, 8 s):
  0.20-2.2 s  "From Haskell to Silicon" (bottom centre)
  5.0 s-end   layer legend (bottom right) and the "rendered, not fabricated" note (top left)
  7.0-9.5 s   "Built with Clash from Haskell" (centre; >= 1.5 s readable, slow fade over black)
  fade from black over 0-0.25 s, scene to black over 7.5-8.0 s, 1.5 s of black appended (9.5 s, loops through black)
Text stays inside a 5 % safe zone; sizes scale with the frame height.
"""
import glob
import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

FPS, DUR = 24, 9.5          # 8 s rendered + 1.5 s of black for the outro text
OUTRO_IN, OUTRO_OUT = 7.0, 8.7   # outro text fully visible from 7.25 s, fades out 8.7-9.5 s
FONT_DIR = "/usr/share/fonts/rsms-inter-fonts"
LEGEND = [("met3", (255, 140, 8)), ("met2", (0, 204, 166)), ("met1", (51, 128, 242)),
          ("li1", (115, 80, 204)), ("poly", (191, 31, 26)), ("diffusion", (26, 115, 51))]
NOTE = "Rendered from the GDSII layout (SkyWater sky130) · not fabricated · height ×2.5"


def font(name, size):
    try:
        return ImageFont.truetype(os.path.join(FONT_DIR, name), int(size))
    except OSError:
        return ImageFont.load_default()


def ramp(t, a, b):
    if b <= a:
        return 1.0 if t >= a else 0.0
    return min(1.0, max(0.0, (t - a) / (b - a)))


def text_centered(d, cx, y, s, f, alpha, fill=(235, 238, 245)):
    w = d.textlength(s, font=f)
    o = max(1, f.size // 18)                     # soft drop shadow for busy backgrounds
    d.text((cx - w / 2 + o, y + o), s, font=f, fill=(0, 0, 0, int(200 * alpha)))
    d.text((cx - w / 2, y), s, font=f, fill=(*fill, int(255 * alpha)))


def compose(img, t):
    W, H = img.size
    u = H / 1080.0
    safe = 0.05 * min(W, H)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    a = ramp(t, 0.2, 0.7) * (1 - ramp(t, 1.6, 2.2))
    if a > 0:
        text_centered(d, W / 2, H - safe - 70 * u, "From Haskell to Silicon", font("Inter-Medium.ttf", 44 * u), a)

    a = ramp(t, 5.0, 5.4)
    if a > 0:
        fs, sw, dy = 24 * u, 22 * u, 36 * u
        f = font("Inter-Medium.ttf", fs)
        pw = sw + 12 * u + max(d.textlength(n, font=f) for n, _ in LEGEND) + 36 * u
        ph = len(LEGEND) * dy + 24 * u
        x0, y0 = W - safe - pw, H - safe - ph
        d.rounded_rectangle((x0, y0, x0 + pw, y0 + ph), 10 * u, fill=(10, 14, 20, int(180 * a)))
        for i, (n, col) in enumerate(LEGEND):
            y = y0 + 14 * u + i * dy
            d.rounded_rectangle((x0 + 16 * u, y, x0 + 16 * u + sw, y + sw), 4 * u, fill=(*col, int(255 * a)))
            d.text((x0 + 16 * u + sw + 12 * u, y - 2 * u), n, font=f, fill=(230, 234, 242, int(255 * a)))
        fn = font("Inter-Regular.ttf", 20 * u)
        d.text((safe, safe), NOTE, font=fn, fill=(184, 192, 204, int(230 * a)))

    out = Image.alpha_composite(img.convert("RGBA"), ov)
    g = ramp(t, 0.0, 0.25) * (1 - ramp(t, 7.5, 8.0))
    if g < 1:
        out = Image.blend(Image.new("RGBA", out.size, (0, 0, 0, 255)), out, g)

    # outro text on top of the fade: in over 0.25 s, readable >= 1.5 s, slow fade out over black
    a = ramp(t, OUTRO_IN, OUTRO_IN + 0.25) * (1 - ramp(t, OUTRO_OUT, DUR))
    if a > 0:
        ot = Image.new("RGBA", out.size, (0, 0, 0, 0))
        text_centered(ImageDraw.Draw(ot), W / 2, H / 2 - 30 * u, "Built with Clash from Haskell",
                      font("Inter-SemiBold.ttf", 52 * u), a)
        out = Image.alpha_composite(out, ot)
    return out.convert("RGB")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fdir, base = args[0], args[1]
    mode = args[2] if len(args) > 2 else "wide"
    stills = []
    if "--stills" in sys.argv:
        stills = [float(v) for v in sys.argv[sys.argv.index("--stills") + 1].split(",")]
    frames = sorted(glob.glob(os.path.join(fdir, "[0-9]*.png")))
    tmp = base + "_frames"
    os.makedirs(tmp, exist_ok=True)
    n_out = int(round(DUR * FPS))
    for i in range(n_out):
        t = i / FPS
        # past the rendered frames (the scene is black there anyway): black frames
        img = Image.open(frames[i]) if i < len(frames) else Image.new("RGB", Image.open(frames[-1]).size)
        if mode == "square":
            W, H = img.size
            s = min(W, H)
            img = img.crop(((W - s) // 2, (H - s) // 2, (W + s) // 2, (H + s) // 2))
        out = compose(img, t)
        out.save(os.path.join(tmp, "%04d.png" % (i + 1)))
        for ts in stills:
            if abs(t - ts) < 0.5 / FPS:
                out.save("%s_t%.2f.png" % (base, ts))
    inp = ["-framerate", str(FPS), "-i", os.path.join(tmp, "%04d.png")]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inp, "-c:v", "libopenh264", "-b:v", "16M",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", base + ".mp4"], check=True)
    print("wrote", base + ".mp4")
    if "--prores" in sys.argv:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inp, "-c:v", "prores_ks", "-profile:v", "3",
                        "-pix_fmt", "yuv422p10le", base + ".mov"], check=True)
        print("wrote", base + ".mov")


if __name__ == "__main__":
    main()
