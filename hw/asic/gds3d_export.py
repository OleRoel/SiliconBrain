# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Export a rectangular crop of a sky130 GDS for 3D rendering (KLayout batch).
#
#   klayout -b -r hw/asic/gds3d_export.py -rd gds=<file.gds> -rd box=x1,y1,x2,y2 -rd out=<file.json>
#
# Writes {"box": [x1, y1, x2, y2], "layers": {name: [[[x, y], ...], ...]}} with
# the merged shapes of each layer, clipped to the box, split into trapezoids
# (no holes), in um relative to the box's lower left corner. Read by
# hw/asic/gds3d_blender.py; `make asic-render3d` runs both.
import json
import pya

LAYERS = {
    "diff": (65, 20), "tap": (65, 44), "poly": (66, 20), "licon": (66, 44),
    "li1": (67, 20), "mcon": (67, 44), "met1": (68, 20), "via": (68, 44),
    "met2": (69, 20), "via2": (69, 44), "met3": (70, 20), "via3": (70, 44),
    "met4": (71, 20), "via4": (71, 44), "met5": (72, 20),
}

x1, y1, x2, y2 = (float(v) for v in box.split(","))  # noqa: F821 (set with -rd)
ly = pya.Layout()
ly.read(gds)                                          # noqa: F821
top = ly.top_cell()
dbu = ly.dbu
clip = pya.Box(int(round(x1 / dbu)), int(round(y1 / dbu)), int(round(x2 / dbu)), int(round(y2 / dbu)))
clip_r = pya.Region(clip)

data = {"box": [x1, y1, x2, y2], "layers": {}}
total = 0
for name, (ln, dt) in LAYERS.items():
    li = ly.find_layer(ln, dt)
    if li is None:
        continue
    r = pya.Region(top.begin_shapes_rec_touching(li, clip)) & clip_r
    r.merge()
    polys = []
    for p in r.decompose_trapezoids_to_region().each():
        polys.append([[round(pt.x * dbu - x1, 4), round(pt.y * dbu - y1, 4)] for pt in p.each_point_hull()])
    data["layers"][name] = polys
    total += len(polys)
    print("%-6s %6d" % (name, len(polys)))
with open(out, "w") as f:                             # noqa: F821
    json.dump(data, f)
print("wrote %s: %d shapes" % (out, total))           # noqa: F821
