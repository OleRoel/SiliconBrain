# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Animated fly-in over a GDS crop (storyboard of 2026-11-01), Blender.
#
#   blender -b -P hw/asic/gds3d_anim.py -- <crop.json> <die.png> <die box x1,y1,x2,y2> <frames dir>
#
# Renders raw frames <frames dir>/0001.png ...; the 2D overlays (titles, legend,
# fades) and the video encoding are done by hw/asic/anim_post.py.
#
# Timeline (seconds; 24 fps, 8 s = 192 frames):
#   0-1  wide shot of the whole die (the 2D overview render as a texture)
#   1-3  log-scale dolly-in onto the crop, orbit starts; diffusion 1.6 s, poly 2.2 s
#   3-5  layers slide up: li1 3.0, met1 3.5 (glow), met2 4.0 (light), met3 4.5 (glint);
#        orbit to 40 deg, focus on met3
#   5-7  static 3/4 view, met3 70 % opaque, layers exploded by +20 %, scale bar
#   7-8  pull-out, explosion and opacity reset (fade to black in post)
# Options (environment): ENGINE=EEVEE|CYCLES, RENDER3D_DEVICE=HIP|CPU, SAMPLES,
# RES=WxH (default 1920x1080), ZSCALE (2.5), FRAMES_ONLY=a-b (render a frame range).
import json
import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
src, die_png = os.path.abspath(argv[0]), os.path.abspath(argv[1])
dx1, dy1, dx2, dy2 = (float(v) for v in argv[2].split(","))
outdir = os.path.abspath(argv[3])
env = os.environ.get
engine = env("ENGINE", "EEVEE").upper()
samples = int(env("SAMPLES", "64"))
rw, rh = (int(v) for v in env("RES", "1920x1080").split("x"))
zs = float(env("ZSCALE", "2.5"))
FPS, DUR = 24, 8.0
N = int(FPS * DUR)

# same layer stack as hw/asic/gds3d_blender.py: (z0, z1, colour, metallic, roughness)
STACK = {
    "diff":  (0.00, 0.12, (0.10, 0.45, 0.20), 0.0, 0.5),
    "tap":   (0.00, 0.12, (0.10, 0.45, 0.20), 0.0, 0.5),
    "poly":  (0.12, 0.30, (0.75, 0.12, 0.10), 0.0, 0.4),
    "licon": (0.12, 0.94, (0.75, 0.70, 0.95), 1.0, 0.3),
    "li1":   (0.94, 1.04, (0.45, 0.30, 0.80), 0.0, 0.45),
    "mcon":  (1.04, 1.38, (0.85, 0.80, 1.00), 1.0, 0.25),
    "met1":  (1.38, 1.74, (0.20, 0.50, 0.95), 0.9, 0.25),
    "via":   (1.74, 2.00, (0.75, 0.88, 1.00), 1.0, 0.2),
    "met2":  (2.00, 2.36, (0.00, 0.80, 0.65), 0.9, 0.2),
    "via2":  (2.36, 2.79, (0.65, 1.00, 0.90), 1.0, 0.2),
    "met3":  (2.79, 3.635, (1.00, 0.55, 0.03), 0.9, 0.2),
    "via3":  (3.635, 4.02, (1.00, 0.88, 0.50), 1.0, 0.2),
}
# (appear time s, layers)
BUILD = [(1.6, ["diff", "tap"]), (2.2, ["poly"]), (3.0, ["licon", "li1"]),
         (3.5, ["mcon", "met1"]), (4.0, ["via", "met2"]), (4.5, ["via2", "met3", "via3"])]

data = json.load(open(src))
x1, y1, x2, y2 = data["box"]
W, H = x2 - x1, y2 - y1

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = FPS
scene.frame_start, scene.frame_end = 1, N


def fr(t):
    return 1 + t * FPS


def key(socket_or_obj, path, t, value, index=-1):
    if index >= 0:
        getattr(socket_or_obj, path)[index] = value
    else:
        setattr(socket_or_obj, path, value)
    socket_or_obj.keyframe_insert(path, index=index, frame=fr(t))


def material(name, col, metallic, rough, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    b.inputs["Alpha"].default_value = alpha
    b.inputs["Emission Color"].default_value = (*col, 1.0)
    b.inputs["Emission Strength"].default_value = 0.0
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = "BLENDED"
    return m


def bsdf(o, inp):
    return o.data.materials[0].node_tree.nodes["Principled BSDF"].inputs[inp]


def extrude(name, polys, z0, z1):
    verts, faces = [], []
    for p in polys:
        n = len(p)
        if n < 3:
            continue
        base = len(verts)
        verts += [(x, y, z0) for x, y in p] + [(x, y, z1) for x, y in p]
        faces.append(tuple(base + i for i in reversed(range(n))))
        faces.append(tuple(base + n + i for i in range(n)))
        for i in range(n):
            j = (i + 1) % n
            faces.append((base + i, base + j, base + n + j, base + n + i))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


# ---- the layers -------------------------------------------------------------
objs = {}
for name, (z0, z1, col, met, rough) in STACK.items():
    polys = data["layers"].get(name, [])
    if polys:
        o = extrude(name, polys, z0 * zs, z1 * zs)
        o.data.materials.append(material(name, col, met, rough, 0.0))
        objs[name] = o

for t0, group in BUILD:
    for n in group:
        if n not in objs:
            continue
        o = objs[n]
        a = bsdf(o, "Alpha")
        key(a, "default_value", 0.0, 0.0)
        key(a, "default_value", t0, 0.0)
        key(a, "default_value", t0 + 0.5, 1.0)
        key(o, "location", 0.0, -3.0 * zs, 2)
        key(o, "location", t0, -3.0 * zs, 2)
        key(o, "location", t0 + 0.55, 0.0, 2)
        # scene 3: explode by +20 % of each layer's height, scene 4: reset
        z0 = STACK[n][0] * zs
        key(o, "location", 5.2, 0.0, 2)
        key(o, "location", 5.8, 0.2 * z0, 2)
        key(o, "location", 7.0, 0.2 * z0, 2)
        key(o, "location", 7.4, 0.0, 2)

for n in ("met3", "via3"):                 # met3 70 % in the hold, then back to 100 %
    if n in objs:
        a = bsdf(objs[n], "Alpha")
        key(a, "default_value", 5.0, 1.0)
        key(a, "default_value", 5.4, 0.7)
        key(a, "default_value", 7.0, 0.7)
        key(a, "default_value", 7.3, 1.0)


def pulse(o, t, peak, rise=0.15, fall=0.5):
    e = bsdf(o, "Emission Strength")
    key(e, "default_value", t, 0.0)
    key(e, "default_value", t + rise, peak)
    key(e, "default_value", t + rise + fall, 0.0)


if "met1" in objs:
    pulse(objs["met1"], 3.5, 0.6)          # subtle glow
if "met2" in objs:
    pulse(objs["met2"], 4.0, 1.0)
if "met3" in objs:
    pulse(objs["met3"], 4.5, 3.0, 0.12, 0.45)   # glint

# ---- silicon, die texture, scale bar ----------------------------------------
pad = 6.0
slab = extrude("substrate", [[[0, -pad], [W, -pad], [W, H], [0, H]]], -0.6 * zs, 0.0)
slab.data.materials.append(material("si", (0.025, 0.03, 0.045), 0.2, 0.35, 1.0))

# the whole die as a textured plane (crop at its true position), emission only
lx1, ly1, lx2, ly2 = dx1 - x1, dy1 - y1, dx2 - x1, dy2 - y1
die = extrude("die", [[[lx1, ly1], [lx2, ly1], [lx2, ly2], [lx1, ly2]]], -0.6 * zs - 0.02, -0.6 * zs - 0.01)
mesh = die.data
uv = mesh.uv_layers.new()
for poly in mesh.polygons:
    for li in poly.loop_indices:
        v = mesh.vertices[mesh.loops[li].vertex_index].co
        uv.data[li].uv = ((v.x - lx1) / (lx2 - lx1), (v.y - ly1) / (ly2 - ly1))
dm = bpy.data.materials.new("die")
dm.use_nodes = True
nt = dm.node_tree
for nd in list(nt.nodes):
    nt.nodes.remove(nd)
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = bpy.data.images.load(die_png)
tex.interpolation = "Cubic"
emi = nt.nodes.new("ShaderNodeEmission")
outn = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(tex.outputs["Color"], emi.inputs["Color"])
nt.links.new(emi.outputs["Emission"], outn.inputs["Surface"])
mesh.materials.append(dm)
es = emi.inputs["Strength"]
key(es, "default_value", 0.0, 1.0)
key(es, "default_value", 2.0, 1.0)
key(es, "default_value", 2.8, 0.12)
key(es, "default_value", 7.0, 0.12)
key(es, "default_value", 7.8, 0.6)

bar_y = -2.2
white = material("label", (0.92, 0.94, 1.0), 0.0, 0.5, 0.0)
white.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 2.0
bar_parts = [extrude("scalebar", [[[1.0, bar_y - 0.35], [11.0, bar_y - 0.35], [11.0, bar_y + 0.35], [1.0, bar_y + 0.35]]], 0.0, 0.08)]
for xe in (1.0, 11.0):
    bar_parts.append(extrude("tick", [[[xe - 0.12, bar_y - 0.9], [xe + 0.12, bar_y - 0.9],
                                      [xe + 0.12, bar_y + 0.9], [xe - 0.12, bar_y + 0.9]]], 0.0, 0.08))
cu = bpy.data.curves.new("label", "FONT")
cu.body = "10 µm"
cu.size = 1.6
cu.align_x = "CENTER"
lab = bpy.data.objects.new("label", cu)
lab.location = (6.0, bar_y - 2.6, 0.05)
scene.collection.objects.link(lab)
for o in bar_parts + [lab]:
    o.data.materials.append(white)
wa = white.node_tree.nodes["Principled BSDF"].inputs["Alpha"]
key(wa, "default_value", 5.0, 0.0)
key(wa, "default_value", 5.4, 1.0)

# ---- camera: baked per frame (log-scale zoom, orbit, holds) ------------------
cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 50
cam_data.sensor_width = 36
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
focus = bpy.data.objects.new("focus", None)
scene.collection.objects.link(focus)
cam_data.dof.use_dof = True
cam_data.dof.focus_object = focus

die_c = Vector(((lx1 + lx2) / 2, (ly1 + ly2) / 2 - 0.02 * (ly2 - ly1), 0.0))   # a bit low: steep view
crop_c = Vector((W / 2, H / 2 - 6.0, 1.2 * zs))     # in front of the centre: scale bar in frame
met3_c = Vector((W / 2, H / 2, 3.2 * zs))
D_WIDE, D_NEAR, D_HOLD = (lx2 - lx1) * 2.45, W * 1.75, W * 2.0


def smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def lerp(a, b, u):
    return a + (b - a) * u


def cam_state(t):
    """(target, distance, azimuth deg, elevation deg, f-stop, focus point)"""
    if t < 1.0:                                     # scene 0: slow drift on the wide shot
        u = t / 1.0
        return die_c, D_WIDE * lerp(1.04, 1.0, u), 0.0, 72.0, 32.0, die_c
    if t < 3.0:                                     # scene 1: log dolly-in, orbit starts
        u = smooth((t - 1.0) / 2.0)
        d = math.exp(lerp(math.log(D_WIDE), math.log(D_NEAR), u))
        k = (D_WIDE - d) / (D_WIDE - D_NEAR)        # target follows the distance linearly
        tgt = die_c.lerp(crop_c, k)
        return tgt, d, lerp(0.0, 12.0, u), lerp(72.0, 38.0, u), lerp(32.0, 4.0, u), tgt
    if t < 5.0:                                     # scene 2: orbit to 40 deg, focus on met3
        u = smooth((t - 3.0) / 2.0)
        return crop_c, lerp(D_NEAR, D_HOLD, u), lerp(12.0, 40.0, u), lerp(38.0, 34.0, u), lerp(4.0, 1.2, u), crop_c.lerp(met3_c, u)
    if t < 7.0:                                     # scene 3: static 3/4 hold
        return crop_c, D_HOLD, 40.0, 34.0, 1.2, met3_c
    u = smooth((t - 7.0) / 1.0)                     # scene 4: pull-out (fade in post)
    d = math.exp(lerp(math.log(D_HOLD), math.log(D_HOLD * 8), u))
    return crop_c, d, lerp(40.0, 48.0, u), lerp(34.0, 50.0, u), lerp(1.2, 16.0, u), met3_c


for f in range(1, N + 1):
    t = (f - 1) / FPS
    tgt, d, az, el, fstop, fp = cam_state(t)
    az, el = math.radians(az), math.radians(el)
    off = Vector((-math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el))) * d
    cam.location = tgt + off
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = (-off).to_track_quat("-Z", "Y")
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_quaternion", frame=f)
    cam_data.clip_start = max(0.05, d * 0.003)
    cam_data.clip_end = d * 20
    cam_data.keyframe_insert("clip_start", frame=f)
    cam_data.keyframe_insert("clip_end", frame=f)
    cam_data.dof.aperture_fstop = fstop
    cam_data.dof.keyframe_insert("aperture_fstop", frame=f)
    focus.location = fp
    focus.keyframe_insert("location", frame=f)
for fc in (cam.animation_data.action.fcurves if hasattr(cam.animation_data.action, "fcurves") else []):
    for kp in fc.keyframe_points:
        kp.interpolation = "LINEAR"

# ---- lights: key (warm, gold reflections), fill (soft blue), rim; met2 accent ----
tgt_l = bpy.data.objects.new("light_target", None)
tgt_l.location = crop_c
scene.collection.objects.link(tgt_l)


def light(name, loc, energy, col, size):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.color, ld.size = energy, col, size
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    c = lo.constraints.new("TRACK_TO")
    c.target = tgt_l
    c.track_axis = "TRACK_NEGATIVE_Z"
    scene.collection.objects.link(lo)
    return ld


cx, cy = W / 2, H / 2
k = (W / 30) ** 2
key_l = light("key", (cx - W, cy - 0.3 * H, W * 1.3), 60000 * k, (1.0, 0.90, 0.75), W * 0.8)
light("fill", (cx + 0.2 * W, cy - H * 1.4, W * 0.9), 12000 * k, (0.75, 0.85, 1.0), W)
light("rim", (cx + W * 0.9, cy + H * 1.1, W * 0.6), 40000 * k, (0.55, 0.75, 1.0), W * 0.6)
key(key_l, "energy", 4.0, 60000 * k)       # "stronger lighting" when met2 lands
key(key_l, "energy", 4.25, 95000 * k)
key(key_l, "energy", 4.9, 60000 * k)

world = bpy.data.worlds.new("world")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.006, 0.012, 1)
scene.world = world

# ---- render settings ----------------------------------------------------------
scene.render.use_motion_blur = True
if hasattr(scene.render, "motion_blur_shutter"):
    scene.render.motion_blur_shutter = 0.5           # 180 deg
if engine == "EEVEE":
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = samples
    if hasattr(scene.eevee, "motion_blur_shutter"):
        scene.eevee.motion_blur_shutter = 0.5
else:
    scene.render.engine = "CYCLES"
    if env("RENDER3D_DEVICE", "HIP").upper() == "HIP":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "HIP"
        prefs.get_devices()
        for dv in prefs.devices:
            dv.use = dv.type in ("HIP", "CPU")      # GPU + CPU together
        scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
scene.render.resolution_x, scene.render.resolution_y = rw, rh
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Punchy"
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = os.path.join(outdir, "")
scene.render.use_overwrite = False      # resumable: frames already on disk are skipped
scene.render.use_placeholder = True
if env("FRAMES_ONLY"):
    a, b = (int(v) for v in env("FRAMES_ONLY").split("-"))
    scene.frame_start, scene.frame_end = a, b
os.makedirs(outdir, exist_ok=True)
bpy.ops.render.render(animation=True)
print("wrote frames %d-%d to %s" % (scene.frame_start, scene.frame_end, outdir))
