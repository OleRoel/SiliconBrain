# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Render a sky130 GDS as a presentation image (KLayout batch mode, no GUI).
#
#   klayout -b -r hw/asic/render_gds.py -rd gds=<file.gds> -rd out=<file.png> \
#           [-rd box=x1,y1,x2,y2] [-rd size=WxH] [-rd oversampling=N] [-rd style=overview|closeup]
#
# box is in um (default: the whole top cell, padded to the image's aspect ratio).
# style picks which layers are drawn: 'overview' hides the front-end layers
# (diffusion, poly, li1: on this die the filler cells cover the whole core with
# them) and shows the routing; 'closeup' draws every layer from the wells up.
# `make asic-render` calls this from the LibreLane container.
import pya

gds_path = gds                                       # noqa: F821 (set with -rd)
out_path = out                                       # noqa: F821
style_name = globals().get("style", "overview")
w, h = (int(v) for v in globals().get("size", "2400x2400").split("x"))
osamp = int(globals().get("oversampling", "2"))

BG = 0x0A0E14

# (layer, datatype, name, colour, dither pattern (0 = solid, 1 = hollow), shown in overview)
LAYERS = [
    (64, 20, "nwell", 0x1B2333, 0, False),
    (65, 20, "diff", 0x2E7D32, 0, False),
    (66, 20, "poly", 0xC62828, 0, False),
    (67, 20, "li1", 0x6A4C93, 0, False),
    (67, 44, "mcon", 0xB39DDB, 0, False),
    (68, 20, "met1", 0x14243A, 0, True),
    (68, 44, "via", 0x3A6EA5, 0, True),
    (69, 20, "met2", 0x00BFA5, 0, True),
    (69, 44, "via2", 0xA7FFEB, 0, True),
    (70, 20, "met3", 0xFFB300, 0, True),
    (70, 44, "via3", 0xFFE082, 0, True),
    (71, 20, "met4", 0x5A2A35, 1, True),
    (71, 44, "via4", 0x5A2A35, 1, True),
    (72, 20, "met5", 0x3A3F4A, 1, True),
]

# close-up: every layer, solid, darker at the bottom and brighter at the top
# (KLayout's hatch patterns do not scale with the zoom and alias into moire)
CLOSEUP = {
    "nwell": (0x101826, 0), "diff": (0x1B5E20, 0), "poly": (0x8E1B1B, 0),
    "li1": (0x4A3A78, 0), "mcon": (0x9C8ADB, 0), "met1": (0x1565C0, 0),
    "via": (0x90CAF9, 0), "met2": (0x00BFA5, 0), "via2": (0xA7FFEB, 0),
    "met3": (0xFFB300, 0), "via3": (0xFFE082, 0), "met4": (0xFF5252, 1),
    "via4": (0xFF8A80, 1), "met5": (0xE0E0E0, 1),
}
if style_name == "closeup":
    LAYERS = [(ln, dt, n, CLOSEUP[n][0], CLOSEUP[n][1], ov) for (ln, dt, n, _c, _d, ov) in LAYERS]

view = pya.LayoutView()
view.set_config("background-color", "#%06x" % BG)
view.set_config("grid-visible", "false")
view.set_config("text-visible", "false")
view.set_config("cell-box-visible", "false")
view.set_config("bitmap-oversampling", str(osamp))
view.set_config("default-text-size", "0")
cv_index = view.load_layout(gds_path, False)
view.max_hier()
view.clear_layers()

for (ln, dt, name, col, dither, in_overview) in LAYERS:
    if style_name == "overview" and not in_overview:
        continue
    lp = pya.LayerPropertiesNode()
    lp.source = "%d/%d@%d" % (ln, dt, cv_index + 1)
    lp.name = name
    lp.fill_color = col
    lp.frame_color = col
    lp.dither_pattern = dither
    lp.width = 0
    lp.visible = True
    view.insert_layer(view.end_layers(), lp)

layout = view.cellview(cv_index).layout()
bbox = layout.top_cell().dbbox()
if "box" in globals():
    x1, y1, x2, y2 = (float(v) for v in box.split(","))  # noqa: F821
    bbox = pya.DBox(x1, y1, x2, y2)
# pad the box to the image's aspect ratio (centred)
ar = w / h
if bbox.width() / bbox.height() < ar:
    d = (bbox.height() * ar - bbox.width()) / 2
    bbox = pya.DBox(bbox.left - d, bbox.bottom, bbox.right + d, bbox.top)
else:
    d = (bbox.width() / ar - bbox.height()) / 2
    bbox = pya.DBox(bbox.left, bbox.bottom - d, bbox.right, bbox.top + d)

view.zoom_box(bbox)
view.save_image_with_options(out_path, w, h, 0, osamp, 0, bbox, False)
print("wrote %s (%dx%d, box %s)" % (out_path, w, h, bbox))
