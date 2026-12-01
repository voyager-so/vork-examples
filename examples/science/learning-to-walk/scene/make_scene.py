#!/usr/bin/env python3
"""Write a motion-blurred world and a readout canvas from one MuJoCo rollout.

Render the world to generated/plates/NAME, then render the canvas over those frames.

The camera, the lights and the room never move. The body runs on a belt painted on the floor:
the belt's lines travel backwards at the belt speed and the body's simulated positions are
shifted back by the belt's travel, which is a change of viewpoint and nothing else: every pose
is a simulation state. Belt speed follows the body's own forward speed, smoothed over about a
second, so a body that speeds up, slows down or veers drifts in the frame. With --release the
belt stops following at that moment and holds its speed (at least --belt-min), so a body that
has fallen is carried off. Each clip is turned about the vertical so its direction of travel
runs along the belt.

The readout shows which body the snapshot was trained on (--body), its training-step count,
its evaluation reward and its run's reward curve (from the training run's metrics.json), and
the body's forward speed over the ground, ten readings a second, with marks at Usain Bolt's
100 m record average and peak.
"""
import argparse
import json
import shutil

import numpy as np

from lettering import label as text
from paths import GENERATED, HERE

BOLT_AVG = 100.0 / 9.58     # m/s: the 100 m world record, 9.58 s, Berlin 2009
BOLT_PEAK = 12.32           # m/s: maximum in that race, from the IAAF laser data (Bioengineering 2023, 10(11), 1254)

ap = argparse.ArgumentParser()
ap.add_argument("rollout")
ap.add_argument("name")
ap.add_argument("--t0", type=float, default=0.0)
ap.add_argument("--t1", type=float, default=None)
ap.add_argument("--res", default="640x360")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--tail-frames", type=int, default=0, help="additional frames at the end of the edit")
ap.add_argument("--metrics", default="", help="metrics.json of the training run; adds the readout canvas")
ap.add_argument("--step", type=int, default=0, help="training step of this snapshot")
ap.add_argument("--no-blur", action="store_true")
ap.add_argument("--release", type=float, default=None, help="rollout time at which the belt stops following the body and holds its speed")
ap.add_argument("--belt-min", type=float, default=1.4, help="least belt speed after --release, m/s")
ap.add_argument("--body", default="STOCK", help="readout text for the body this snapshot was trained on")
ap.add_argument("--body-new", action="store_true", help="the body changed at this clip: highlight the line")
ap.add_argument("--caption", default="", help="a line of text over the picture")
ap.add_argument("--caption-at", type=float, default=0.0, help="clip time at which the caption appears")
a = ap.parse_args()
W, H = map(int, a.res.split("x"))

body = json.loads((GENERATED / "buffers" / "anat.json").read_text())
r = np.load(a.rollout)
dt = float(r["timestep"])
t1 = a.t1 if a.t1 is not None else float(r["time"][-1])
i0 = int(round(a.t0 / dt))
frames = max(1, int(round((t1 - a.t0) * a.fps)))
duration = frames / a.fps
i_end = min(len(r["time"]) - 1, i0 + int(round(duration / dt)))
names = [str(b) for b in r["bodies"]]
PELVIS = names.index("pelvis")


def smooth(x, seconds, rate):
    sig = max(1, int(seconds * rate))
    pad = np.concatenate([np.repeat(x[:1], 3 * sig), x, np.repeat(x[-1:], 3 * sig)])      # full window at both ends
    kern = np.exp(-0.5 * (np.arange(-3 * sig, 3 * sig + 1) / sig) ** 2)
    return np.convolve(pad, kern / kern.sum(), mode="valid")


# ---- the simulation, seen from beside the belt ---------------------------------------------------
P = r["xpos"].astype(np.float64)            # T,B,3   MuJoCo world: x forward, y left, z up
Q = r["xquat"].astype(np.float64)           # T,B,4   w,x,y,z
i_rel = int(round(a.release / dt)) if a.release is not None else None
# turn the clip so that its travel runs along the belt (a constant turn about the vertical)
i_far = min(i_rel, i_end) if i_rel is not None else i_end
went = P[i_far, PELVIS, :2] - P[i0, PELVIS, :2]
yaw = -np.arctan2(went[1], went[0]) if np.hypot(*went) > 1.0 else 0.0
c, s = np.cos(yaw), np.sin(yaw)
P = np.stack([c * P[..., 0] - s * P[..., 1], s * P[..., 0] + c * P[..., 1], P[..., 2]], -1)
qz = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
w0, x0_, y0_, z0_ = qz
w1, x1_, y1_, z1_ = Q[..., 0], Q[..., 1], Q[..., 2], Q[..., 3]
Q = np.stack([w0 * w1 - z0_ * z1_, w0 * x1_ - z0_ * y1_, w0 * y1_ + z0_ * x1_, w0 * z1_ + z0_ * w1], -1)   # yaw * q

forward = np.gradient(P[:, PELVIS, 0], dt)              # the body's speed over the ground, along the belt
belt = smooth(forward, 0.45, 1 / dt)                     # the belt follows it, slowly
if i_rel is not None:
    u = np.clip((r["time"][i_rel:] - r["time"][i_rel]) / 0.3, 0, 1)
    belt[i_rel:] = belt[i_rel] + (max(belt[i_rel], a.belt_min) - belt[i_rel]) * u * u * (3 - 2 * u)
travel = np.concatenate([[0.0], np.cumsum(0.5 * (belt[1:] + belt[:-1]) * dt)])
travel -= travel[i0]
P[..., 0] -= travel[:, None] + P[i0, PELVIS, 0]          # the body starts each clip on the belt's centre mark
P[..., 1] -= P[i0, PELVIS, 1]
speed = np.maximum(smooth(forward, 0.2, 1 / dt), 0.0)    # for the readout

STEP = 2  # keep every second physics pose
sel = np.arange(i0, min(len(r["time"]), i_end + 4 * STEP), STEP)   # a little past the end for the last shutter
times = (sel - i0) * dt


def to_vork(p):
    """MuJoCo (x forward, y left, z up) -> vork (Y up)."""
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


xpos = to_vork(P[sel])
q = Q[sel]
quat = np.concatenate([to_vork(q[..., 1:4]), q[..., 0:1]], -1)      # x,y,z,w in vork axes
for b in range(quat.shape[1]):                                      # neighbouring keys on one hemisphere
    flip = np.cumsum(np.einsum("ij,ij->i", quat[1:, b], quat[:-1, b]) < 0) % 2
    quat[1:, b][flip == 1] *= -1

blob_name = f"buffers/{a.name}.anim.bin"
blob = open(GENERATED / blob_name, "wb")
buffers = dict(body["buffers"])
geometry = dict(body["geometry"])


def put(name, arr, ty):
    arr = np.ascontiguousarray(arr)
    buffers[name] = {"type": ty, "file": blob_name, "offset": blob.tell(), "count": len(arr)}
    blob.write(arr.tobytes())
    blob.write(b"\0" * ((-blob.tell()) % 4))
    return name


put("k_t", times.astype(np.float32), "f32")
tracks = []
nodes = []
for b, name in enumerate(body["bodies"]):
    nodes.append({"name": f"j_{name}", "translation": xpos[0, b].tolist(), "rotation": quat[0, b].tolist()})
    tracks.append({"path": ["nodes", f"j_{name}", "translation"], "keys": {"times": "k_t", "values": put(f"k_p_{name}", xpos[:, b].astype(np.float32), "vec3")}})
    tracks.append({"path": ["nodes", f"j_{name}", "rotation"], "keys": {"times": "k_t", "values": put(f"k_r_{name}", quat[:, b].astype(np.float32), "vec4")}})
belt_keys = np.stack([-travel[sel], np.zeros(len(sel)), np.zeros(len(sel))], 1)
tracks.append({"path": ["nodes", "lines", "translation"], "keys": {"times": "k_t", "values": put("k_belt", belt_keys.astype(np.float32), "vec3")}})
blob.close()

# ---- look -----------------------------------------------------------------------------------
look = {
    "backdrop": [0.115, 0.235, 0.440], "belt": [0.080, 0.170, 0.330],
    "line": [0.300, 0.470, 0.720], "rim": [0.62, 0.82, 1.0],
    "ambient": [0.50, 0.68, 0.98], "ambient_energy": 0.22,
    "top": 260, "shell": 0.70, "ground": "#274a78",
}
matte = {"specular_roughness": 0.9, "specular_weight": 0.2}
materials = {
    "skin": {"program": "shell", "opacity": "transmittance", "inputs": {"base_opacity": 0.12, "rim_opacity": 0.66, "rim_power": 1.9, "brightness": look["shell"]}},
    "bone": {"inputs": {"base_color": [0.90, 0.86, 0.76], "specular_roughness": 0.75, "specular_weight": 0.35}},
    "backdrop": {"inputs": {"base_color": look["backdrop"], **matte}},
    "belt": {"inputs": {"base_color": look["belt"], **matte}},
    "line": {"inputs": {"base_color": look["line"], **matte}},
    "camera_optics": {"program": "std/camera", "inputs": {"lens": 50, "sensor_width": 36}},
}
joint_names = [f"j_{n}" for n in body["bodies"]]
for mesh, mat, bind in (("skin", "skin", "bind_skin"), ("skeleton", "bone", "bind")):
    nodes.append({"name": mesh, "type": "mesh", "geometry": mesh, "materials": [mat], "light_link_tags": ["body"],
                  "skin": {"joints": joint_names, "inverse_bind_matrices": bind}})

# ---- fixed camera and lights ------------------------------------------------------------------
CAMERA, AIM = [3.3, 1.08, 4.2], [0.0, 0.86, 0.0]


def light(name, size, energy, color, at, size_y=None, body_only=True):
    out = {"name": name, "type": "light", "shape": "rectangle", "size": size, "size_y": size_y or size, "energy": energy,
           "color": color, "translation": at, "target": AIM, "visible_camera": False}
    if body_only:   # light links: the body's lights do not flood the floor
        out["illuminates"] = ["body"]
    return out


nodes += [
    {"name": "camera", "type": "camera", "translation": CAMERA, "target": AIM, "material": "camera_optics"},
    light("key", 3.0, 400, [1.0, 0.95, 0.87], [2.2, 3.4, 4.6]),
    light("top", 2.2, look["top"], [0.92, 0.96, 1.0], [0.3, 4.6, 0.6], body_only=False),   # the pool on the floor and the shadow under the feet
    light("rim_back", 1.2, 560, look["rim"], [-2.6, 2.4, -3.2], size_y=2.6),
    light("rim_front", 1.2, 460, look["rim"], [3.0, 2.2, -3.0], size_y=2.6),
    {"name": "ambient", "type": "light", "shape": "environment", "color": look["ambient"], "energy": look["ambient_energy"]},
]

# ---- room: a seamless backdrop (floor, cove, wall) --------------------------------------------
x0, x1, zf, zb, rad, top = -60.0, 60.0, 14.0, -5.0, 3.0, 14.0
prof = [(zf, 0.0, 0.0, 1.0)]
for k in range(17):
    th = 0.5 * np.pi * k / 16
    prof.append((zb - rad * np.sin(th), rad - rad * np.cos(th), np.sin(th), np.cos(th)))   # z, y, normal z, normal y
prof.append((zb - rad, top, 1.0, 0.0))
RP, RN, RI = [], [], []
for k, (z, y, nz, ny) in enumerate(prof):
    RP += [[x0, float(y), float(z)], [x1, float(y), float(z)]]
    RN += [[0, float(ny), float(nz)], [0, float(ny), float(nz)]]
    if k:
        b = 2 * (k - 1)
        RI += [b, b + 1, b + 3, b, b + 3, b + 2]
buffers.update({"room_p": {"type": "vec3", "data": RP}, "room_n": {"type": "vec3", "data": RN}, "room_i": {"type": "u32", "data": RI}})
geometry["room"] = {"attributes": {"POSITION": "room_p", "NORMAL": "room_n"}, "indices": "room_i"}
nodes.append({"name": "room", "type": "mesh", "geometry": "room", "materials": ["backdrop"]})

# the belt: a darker lane (still) and its lines (moving): one every half metre, a heavier one every
# metre. No sides, no machine. The lines reach far enough ahead for the whole clip's travel.
BELT_HALF = 0.85
reach = float(travel[sel].max()) + 40.0


def quads(strips, y):
    pts, idx = [], []
    for xa, xb, za, zb_ in strips:
        base = len(pts)
        pts.extend([[xa, y, za], [xb, y, za], [xb, y, zb_], [xa, y, zb_]])
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    return pts, idx


lines = []
for k in range(-80, int(2 * reach) + 1):
    xm = 0.5 * k
    half = 0.010 if k % 2 == 0 else 0.004
    lines.append((xm - half, xm + half, BELT_HALF, -BELT_HALF))
rails = [(-40.0, 40.0, zr + 0.012, zr - 0.012) for zr in (-BELT_HALF, BELT_HALF)]
for name, strips, y, mat in (("belt", [(-40.0, 40.0, BELT_HALF, -BELT_HALF)], 0.001, "belt"), ("rails", rails, 0.002, "line"), ("lines", lines, 0.002, "line")):
    pts, idx = quads(strips, y)
    buffers.update({f"{name}_p": {"type": "vec3", "data": pts}, f"{name}_n": {"type": "vec3", "data": [[0, 1, 0]] * len(pts)},
                    f"{name}_i": {"type": "u32", "data": idx}})
    geometry[name] = {"attributes": {"POSITION": f"{name}_p", "NORMAL": f"{name}_n"}, "indices": f"{name}_i"}
    nodes.append({"name": name, "type": "mesh", "geometry": name, "materials": [mat], "visible_shadow": False})

# ---- pass one: the world --------------------------------------------------------------------
shaders = GENERATED / "shaders"
shaders.mkdir(exist_ok=True)
shutil.copyfile(HERE / "shaders" / "shell.slang", shaders / "shell.slang")
scene_duration = f"{frames + a.tail_frames}/{a.fps}"
render = {"resolution": [W, H], "fps": a.fps, "duration": scene_duration, "camera": "camera", "background": look["backdrop"]}
if not a.no_blur:
    render["motion_blur"] = {"shutter": 0.4}
world = {"version": 2, "render": render, "buffers": buffers, "geometry": geometry, "materials": materials,
         "programs": {"shell": {"file": "shaders/shell.slang"}}, "nodes": nodes, "animation": [{"name": "attempt", "tracks": tracks}]}
(GENERATED / f"{a.name}-world.json").write_text(json.dumps(world))

# ---- pass two: the canvas with the readout ------------------------------------------------------
if a.metrics:
    curve = json.load(open(a.metrics))["curve"]
    steps = np.array([cv["step"] for cv in curve], float)
    reward = np.array([cv["reward"] for cv in curve], float)
    here = int(np.argmin(np.abs(steps - a.step)))
    assert abs(steps[here] - a.step) < 1, "the snapshot's step is not on the run's evaluation curve"
    ok = np.isfinite(reward)        # an evaluation that blew up numerically has no reward: the curve skips it
    dim, soft, bright, accent = "rgba(255,255,255,0.24)", "rgba(255,255,255,0.58)", "rgba(255,255,255,0.94)", "#9bd6ff"
    bx = 96.0

    # reward curve
    cy, cw, ch = 696.0, 420.0, 84.0
    lo, hi = min(0.0, reward[ok].min()), reward[ok].max()
    px = bx + cw * steps / steps.max()
    py = cy + ch - ch * (np.where(ok, reward, lo) - lo) / (hi - lo)

    def poly(k0, k1):
        return "M" + "L".join(f"{px[k]:.1f} {py[k]:.1f}" for k in range(k0, k1 + 1) if ok[k])

    mark = here if ok[here] else int(np.flatnonzero(ok[:here + 1])[-1])
    kids = [
        text("curve-label", "REWARD / TRAINING STEP", bx, cy - 28, 15, "rgba(255,255,255,0.46)", spacing=1.5),
        {"name": "curve-axis", "type": "path", "d": f"M{bx} {cy}V{cy + ch}H{bx + cw}", "fill": "none", "stroke": dim, "stroke-width": 1.5},
        {"name": "curve-all", "type": "path", "d": poly(0, len(steps) - 1), "fill": "none", "stroke": dim, "stroke-width": 2, "stroke-linejoin": "round"},
        {"name": "curve-done", "type": "path", "d": poly(0, here) if here else f"M{px[0]:.1f} {py[0]:.1f}h0.1", "fill": "none", "stroke": accent,
         "stroke-width": 3, "stroke-linejoin": "round", "stroke-linecap": "round"},
        {"name": "curve-now", "type": "path", "d": f"M{px[here] - 6:.1f} {py[mark]:.1f}a6 6 0 1 0 12 0a6 6 0 1 0 -12 0Z", "fill": accent},
    ]
    # body, step and reward
    for row, (label, value) in enumerate((("BODY", a.body), ("STEP", f"{a.step:,}"), ("REWARD", f"{reward[here]:,.0f}" if ok[here] else "n/a"))):
        y = 812 + 46 * row
        size = min(37.0, round(270 / (0.6 * max(len(value), 1)), 1))      # the body line shrinks to fit its box
        fill = accent if (row == 0 and a.body_new) else bright
        kids.append(text(f"row{row}-label", label, bx, y + 12, 21, soft, spacing=2))
        kids.append(text(f"row{row}-value", value, bx + 150, y + (37 - size) * 0.7, size, fill, "Medium", width=270, align="right"))
    # Speed: ten outlined readings a second, each visible for its own time window.
    y = 858 + 46 * 2
    kids.append(text("speed-label", "SPEED", bx, y + 12, 21, soft, spacing=2))
    kids.append(text("speed-unit", "m/s", bx + 432, y + 12, 21, soft))
    n_read = int(np.ceil(duration * 10))
    for k in range(n_read):
        ta, tb = k / 10, min((k + 1) / 10, duration)
        v = float(speed[min(i_end, i0 + int(round((ta + 0.05) / dt)))])
        win = [round(ta, 4), round(tb if k < n_read - 1 else duration + 1, 4)]
        kids.append(text(f"speed-{k}", f"{v:.1f}", bx + 150, y, 37, bright, "Medium", width=270, align="right", active=win))
        kids.append(text(f"kmh-{k}", f"{v * 3.6:.0f} km/h", bx + 490, y + 12, 21, soft, active=win))
    # speed gauge with Bolt's marks
    gy, gw, top_speed = 1010.0, 420.0, 15.0
    gauge_t = np.arange(0, duration + 1e-6, 0.05)
    gauge_v = np.array([speed[min(i_end, i0 + int(round(t / dt)))] for t in gauge_t])
    kids += [
        {"name": "gauge-track", "type": "path", "d": f"M{bx} {gy}H{bx + gw}V{gy + 10}H{bx}Z", "fill": "rgba(255,255,255,0.14)"},
        {"name": "gauge-fill", "type": "path", "d": f"M0 0H{gw}V10H0Z", "fill": accent, "translation": [bx, gy, 0],
         "scale": [max(float(gauge_v[0]) / top_speed, 1e-3), 1, 1],
         "animation": [{"tracks": [{"path": ["scale"], "keys": [[round(float(t), 4), [max(min(float(v) / top_speed, 1.0), 1e-3), 1, 1]] for t, v in zip(gauge_t, gauge_v)]}]}]},
    ]
    for tag, mark, label in (("avg", BOLT_AVG, "BOLT 100 m AVG"), ("peak", BOLT_PEAK, "BOLT PEAK")):
        mx = bx + gw * mark / top_speed
        kids.append({"name": f"bolt-{tag}", "type": "path", "d": f"M{mx:.1f} {gy - 7}V{gy + 17}", "fill": "none", "stroke": bright, "stroke-width": 2})
        kids.append(text(f"bolt-{tag}-label", label, mx - (118 if tag == "avg" else -8), gy + 22, 13, soft, spacing=1))
    for sp in (0, 5, 10, 15):
        kids.append(text(f"gauge-{sp}", str(sp), bx + gw * sp / top_speed - 4, gy - 22, 13, "rgba(255,255,255,0.40)"))
    canvas_nodes = [{"name": "plate", "type": "path", "d": "M0 0H1920V1080H0Z", "fill": {"image": "plate", "fit": "fill"}},
                    {"name": "readout", "children": kids}]
    if a.caption:
        size = min(46.0, round(1700 / (0.6 * len(a.caption)), 1))            # one line across the frame
        canvas_nodes.append(text("caption", a.caption, 0, 92, size, bright, "Medium", width=1920, align="center",
                                 active=[round(a.caption_at, 4), duration + 1]))
    canvas = {"version": 2, "composition": {"space": "2d", "viewBox": [0, 0, 1920, 1080]},
              "render": {"resolution": [W, H], "fps": a.fps, "duration": scene_duration, "background": look["ground"]},
              "images": {"plate": {"file": f"plates/{a.name}/%06d.png", "color_space": "sRGB"}}, "nodes": canvas_nodes}
    (GENERATED / f"{a.name}.json").write_text(json.dumps(canvas))
print(a.name, "frames", frames + a.tail_frames, "mean speed", round(float(speed[i0:i_end + 1].mean()), 2), "top", round(float(speed[i0:i_end + 1].max()), 2))
