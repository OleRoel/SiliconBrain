# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Render a GDS crop (JSON from hw/asic/gds3d_export.py) in 3D with Blender.
#
#   blender -b -P hw/asic/gds3d_blender.py -- <crop.json> <out> [WxH] [samples] [zscale] [top layer]
#
# Each layer is extruded to its approximate sky130 height (um, from the PDK's
# layer stack; zscale exaggerates the vertical axis), on a dark silicon slab,
# with a perspective camera looking across the crop. A still goes to <out>
# (PNG); with ANIM_FRAMES > 0 the frames go to <out>0001.png, <out>0002.png, ...
#
# Options (environment):
#   RENDER3D_DEVICE  CPU (default) or HIP (AMD GPU via rocm-hip; Cycles only)
#   ENGINE           CYCLES (default) or EEVEE (fast raster, for animations)
#   CAM_AX/AY/EL     camera offset from the crop centre in crop sizes (left, front, up)
#   CAM_DIST/LENS    camera distance factor and focal length (mm)
#   CAM_TY           aim point in front of (-) / behind (+) the centre, in crop heights
#   MET3_ALPHA       opacity of met3 and via3 (default 1; < 1 shows the routing below)
#   EXPLODE          extra gap (um, before zscale) between the metal levels (default 0)
#   SCALEBAR         length of a scale bar (um) drawn on the silicon in front of the crop
#   ANIM_FRAMES      > 0: animate the layers dropping in from bottom to top, then fading out
import json
import os
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
src, out = os.path.abspath(argv[0]), os.path.abspath(argv[1])   # Blender: relative = to the .blend
w, h = (int(v) for v in (argv[2] if len(argv) > 2 else "1600x1600").split("x"))
samples = int(argv[3]) if len(argv) > 3 else 128
zs = float(argv[4]) if len(argv) > 4 else 2.0
top_layer = argv[5] if len(argv) > 5 else "met3"   # met4/met5: power straps, hide the view


def env(k, d):
    return os.environ.get(k, d)


met3_alpha = float(env("MET3_ALPHA", "1"))
explode = float(env("EXPLODE", "0"))
scalebar = float(env("SCALEBAR", "0"))
frames = int(env("ANIM_FRAMES", "0"))
engine = env("ENGINE", "CYCLES").upper()

# name: (z bottom, z top, colour, metallic, roughness, metal level for EXPLODE)
STACK = {
    "diff":  (0.00, 0.12, (0.10, 0.45, 0.20), 0.0, 0.5, 0),
    "tap":   (0.00, 0.12, (0.10, 0.45, 0.20), 0.0, 0.5, 0),
    "poly":  (0.12, 0.30, (0.75, 0.12, 0.10), 0.0, 0.4, 0),
    "licon": (0.12, 0.94, (0.75, 0.70, 0.95), 1.0, 0.3, 0),
    "li1":   (0.94, 1.04, (0.45, 0.30, 0.80), 0.3, 0.4, 1),
    "mcon":  (1.04, 1.38, (0.85, 0.80, 1.00), 1.0, 0.25, 1),
    "met1":  (1.38, 1.74, (0.20, 0.50, 0.95), 0.9, 0.25, 2),
    "via":   (1.74, 2.00, (0.75, 0.88, 1.00), 1.0, 0.2, 2),
    "met2":  (2.00, 2.36, (0.00, 0.80, 0.65), 0.9, 0.22, 3),
    "via2":  (2.36, 2.79, (0.65, 1.00, 0.90), 1.0, 0.2, 3),
    "met3":  (2.79, 3.635, (1.00, 0.55, 0.03), 0.85, 0.32, 4),
    "via3":  (3.635, 4.02, (1.00, 0.88, 0.50), 1.0, 0.2, 4),
    "met4":  (4.02, 4.865, (0.95, 0.35, 0.30), 1.0, 0.22, 5),
    "via4":  (4.865, 5.37, (1.00, 0.60, 0.55), 1.0, 0.2, 5),
    "met5":  (5.37, 6.63, (0.85, 0.85, 0.88), 1.0, 0.25, 6),
}
# animation order (the user's sequence: diffusion -> poly -> li1 -> met1 -> met2 -> met3)
BUILD = [["diff", "tap"], ["poly"], ["licon", "li1"], ["mcon", "met1"], ["via", "met2"],
         ["via2", "met3", "via3"], ["met4", "via4"], ["met5"]]

data = json.load(open(src))
x1, y1, x2, y2 = data["box"]
W, H = x2 - x1, y2 - y1

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def material(name, col, metallic, rough, alpha=1.0, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    b.inputs["Alpha"].default_value = alpha
    if emit > 0:
        b.inputs["Emission Color"].default_value = (*col, 1.0)
        b.inputs["Emission Strength"].default_value = emit
    if hasattr(m, "surface_render_method"):          # EEVEE: true blending for alpha
        m.surface_render_method = "BLENDED" if (alpha < 1 or frames) else "DITHERED"
    return m


def extrude(name, polys, z0, z1):
    verts, faces = [], []
    for p in polys:
        n = len(p)
        if n < 3:
            continue
        base = len(verts)
        verts += [(x, y, z0) for x, y in p] + [(x, y, z1) for x, y in p]
        faces.append(tuple(base + i for i in reversed(range(n))))        # bottom
        faces.append(tuple(base + n + i for i in range(n)))              # top
        for i in range(n):
            j = (i + 1) % n
            faces.append((base + i, base + j, base + n + j, base + n + i))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


names = list(STACK)
names = names[:names.index(top_layer) + 1]
objs = {}
for name in names:
    z0, z1, col, met, rough, lvl = STACK[name]
    polys = data["layers"].get(name, [])
    if not polys:
        continue
    dz = explode * lvl
    o = extrude(name, polys, (z0 + dz) * zs, (z1 + dz) * zs)
    a = met3_alpha if name in ("met3", "via3") else 1.0
    o.data.materials.append(material(name, col, met, rough, a))
    objs[name] = o

# silicon slab under everything (with room in front for the scale bar)
pad = 6.0 if scalebar > 0 else 0.0
slab = extrude("substrate", [[[0, -pad], [W, -pad], [W, H], [0, H]]], -0.6 * zs, 0.0)
slab.data.materials.append(material("si", (0.025, 0.03, 0.045), 0.2, 0.35))

if scalebar > 0:
    # a bar of SCALEBAR um lying on the silicon in front of the crop, with its label;
    # it sits in the scene, so perspective shortens it like the layout around it
    bar_y = -2.2
    bar = extrude("scalebar", [[[1.0, bar_y - 0.35], [1.0 + scalebar, bar_y - 0.35],
                                [1.0 + scalebar, bar_y + 0.35], [1.0, bar_y + 0.35]]], 0.0, 0.08)
    white = material("label", (0.92, 0.94, 1.0), 0.0, 0.5, 1.0, emit=2.0)
    bar.data.materials.append(white)
    for xe in (1.0, 1.0 + scalebar):          # end ticks
        t = extrude("tick", [[[xe - 0.12, bar_y - 0.9], [xe + 0.12, bar_y - 0.9],
                              [xe + 0.12, bar_y + 0.9], [xe - 0.12, bar_y + 0.9]]], 0.0, 0.08)
        t.data.materials.append(white)
    cu = bpy.data.curves.new("label", "FONT")
    cu.body = "%g µm" % scalebar
    cu.size = 1.6
    cu.align_x = "CENTER"
    lab = bpy.data.objects.new("label", cu)
    lab.location = (1.0 + scalebar / 2, bar_y - 2.6, 0.05)
    lab.data.materials.append(white)
    scene.collection.objects.link(lab)

# camera: perspective, looking across the crop from the lower left, slightly above
cx, cy = W / 2, H / 2
cam_data = bpy.data.cameras.new("cam")
cam_data.dof.use_dof = True
cam_data.dof.aperture_fstop = 2.8
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
ax, ay, el = (float(env(k, d)) for k, d in (("CAM_AX", "0.50"), ("CAM_AY", "0.62"), ("CAM_EL", "0.70")))
cam_data.lens = float(env("CAM_LENS", "50"))
dist = max(W, H) * float(env("CAM_DIST", "1.55"))
cam.location = (cx - dist * ax, cy - dist * ay, dist * el)
target = bpy.data.objects.new("target", None)
target.location = (cx, cy + float(env("CAM_TY", "0.08")) * H, 1.2 * zs)
scene.collection.objects.link(target)
con = cam.constraints.new("TRACK_TO")
con.target = target
con.track_axis = "TRACK_NEGATIVE_Z"
con.up_axis = "UP_Y"
cam_data.dof.focus_object = target
scene.camera = cam


# lights: warm key from the upper left, cool rim from behind, faint fill
def light(name, kind, loc, energy, col, size=None):
    ld = bpy.data.lights.new(name, kind)
    ld.energy = energy
    ld.color = col
    if size is not None:
        ld.size = size
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    c = lo.constraints.new("TRACK_TO")
    c.target = target
    c.track_axis = "TRACK_NEGATIVE_Z"
    scene.collection.objects.link(lo)


light("key", "AREA", (cx - W, cy - 0.3 * H, W * 1.3), 60000 * (W / 30) ** 2, (1.0, 0.92, 0.82), W * 0.8)
light("rim", "AREA", (cx + W * 0.9, cy + H * 1.1, W * 0.6), 40000 * (W / 30) ** 2, (0.55, 0.75, 1.0), W * 0.6)
light("fill", "AREA", (cx, cy - H * 1.4, W * 0.9), 12000 * (W / 30) ** 2, (0.8, 0.85, 1.0), W)

world = bpy.data.worlds.new("world")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.006, 0.012, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
scene.world = world

# ---- animation: each group drops in (and fades in), staggered; hold; all fade out ----
if frames > 0:
    groups = [[n for n in g if n in objs] for g in BUILD]
    groups = [g for g in groups if g]
    fps = 30
    scene.render.fps = fps
    scene.frame_start, scene.frame_end = 1, frames
    fade_out = max(8, frames // 10)              # last ~10 %: everything fades out (loops)
    hold = max(15, frames // 5)                  # complete stack visible
    build_end = frames - fade_out - hold
    step = build_end / len(groups)
    drop = 6.0 * zs
    for k, g in enumerate(groups):
        f0 = 1 + k * step
        f1 = f0 + step * 1.3
        for n in g:
            o = objs[n]
            o.location.z = drop
            o.keyframe_insert("location", index=2, frame=f0)
            o.location.z = 0.0
            o.keyframe_insert("location", index=2, frame=f1)
            bsdf = o.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Alpha"]
            full = bsdf.default_value
            bsdf.default_value = 0.0
            bsdf.keyframe_insert("default_value", frame=f0)
            bsdf.default_value = full
            bsdf.keyframe_insert("default_value", frame=f1)
            bsdf.keyframe_insert("default_value", frame=frames - fade_out)
            bsdf.default_value = 0.0
            bsdf.keyframe_insert("default_value", frame=frames)

if engine == "EEVEE":
    scene.render.engine = "BLENDER_EEVEE"
    ee = scene.eevee
    ee.taa_render_samples = samples
    for attr, val in (("use_raytracing", True), ("use_shadows", True)):
        if hasattr(ee, attr):
            setattr(ee, attr, val)
else:
    scene.render.engine = "CYCLES"
    dev = env("RENDER3D_DEVICE", "CPU").upper()
    if dev == "HIP":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "HIP"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "HIP"
        if not any(d.use for d in prefs.devices):
            raise SystemExit("no HIP device found")
        scene.cycles.device = "GPU"
    else:
        scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
scene.render.resolution_x, scene.render.resolution_y = w, h
scene.render.film_transparent = False
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Punchy"
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = out
if frames > 0:
    bpy.ops.render.render(animation=True)
    print("wrote %s0001.png .. %s%04d.png" % (out, out, frames))
else:
    bpy.ops.render.render(write_still=True)
    print("wrote", out)
