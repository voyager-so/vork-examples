#!/usr/bin/env python3
"""Build the portable Sakura storm scene after running scene/prep.py."""
import json
import os
from pathlib import Path
import shutil

import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

SOURCE = Path(__file__).resolve().parent
EXAMPLE = SOURCE.parent
HERE = EXAMPLE / "generated"
RESOLUTION = (1920, 1080)

shutil.copytree(SOURCE / "shaders", HERE / "shaders", dirs_exist_ok=True)


def height(name):
    """Read the red channel from a 2048 × 2048 ambientCG height map."""
    import OpenEXR

    with OpenEXR.File(str(EXAMPLE / "assets/ambientcg" / f"{name}_2K.exr"),
                      separate_channels=True) as image:
        return image.channels()["R"].pixels.astype(np.float32, copy=False)


rng = np.random.default_rng(11)

FPS, DUR = 24, 16.0
NF = int(FPS * DUR)

# ----------------------------------------------------------------------------- terrain
SRC = height("Terrain004")
S, HS = 3.2, 1600.0            # metres per pixel, metres per unit height
CX, CY = 372.0, 800.0          # hero point in heightmap pixels
yy, xx = np.mgrid[0:2048, 0:2048]
dist_px = np.hypot(xx - CX, (yy - CY) - np.clip(yy - CY, -260, 320))
soft = np.clip((250 - dist_px) / 110, 0, 1)
soft = soft * soft * (3 - 2 * soft)
Hn = SRC * (1 - soft) + ndimage.gaussian_filter(SRC, 3.0) * soft
Y0 = float(ndimage.map_coordinates(Hn, [[CY], [CX]], order=1)[0]) * HS


def ground(x, z):
    px = np.atleast_1d(np.asarray(x, float)) / S + CX
    py = np.atleast_1d(np.asarray(z, float)) / S + CY
    out = ndimage.map_coordinates(Hn, [py, px], order=1, mode="nearest") * HS - Y0
    return out if np.ndim(x) else float(out[0])


def slope_at(x, z, d=3.0):
    return np.hypot(ground(x + d, z) - ground(x - d, z), ground(x, z + d) - ground(x, z - d)) / (2 * d)


data = open(os.path.join(HERE, "data.bin"), "wb")
buffers, geometry = {}, {}


def put(name, arr, ty):
    arr = np.ascontiguousarray(arr)
    buffers[name] = {"type": ty, "file": "data.bin", "offset": data.tell(), "count": len(arr)}
    data.write(arr.tobytes())
    data.write(b"\0" * ((-data.tell()) % 4))
    return name


def grid_mesh(name, X, Z, Y, skip=None):
    """X,Z,Y are (rows, cols) world arrays. skip: bool (rows-1, cols-1) quads to omit."""
    r, c = Y.shape
    dzdr = np.gradient(Z, axis=0); dxdc = np.gradient(X, axis=1)
    gy_r = np.gradient(Y, axis=0) / dzdr
    gy_c = np.gradient(Y, axis=1) / dxdc
    N = np.dstack([-gy_c, np.ones_like(Y), -gy_r])
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    P = np.dstack([X, Y, Z]).reshape(-1, 3).astype(np.float32)
    idx = np.arange(r * c).reshape(r, c)
    a, b, c2, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    quads = np.stack([a, d, c2, a, c2, b], -1)
    if skip is not None:
        quads = quads[~skip]
    I = quads.reshape(-1).astype(np.uint32)
    geometry[name] = {"attributes": {"POSITION": put(name + "_p", P, "vec3"), "NORMAL": put(name + "_n", N.reshape(-1, 3).astype(np.float32), "vec3")},
                      "indices": put(name + "_i", I, "u32")}
    return len(I) // 3


# hero patch: 2x supersampled heights around the flight line
hx0, hx1, hy0, hy1 = CX - 250, CX + 176, CY - 340, CY + 300   # wide enough to hold the spur the move starts on
UP = 2
px = np.linspace(hx0, hx1, int((hx1 - hx0) * UP) + 1)
py = np.linspace(hy0, hy1, int((hy1 - hy0) * UP) + 1)
PX, PY = np.meshgrid(px, py)
HY = ndimage.map_coordinates(Hn, [PY, PX], order=3, mode="nearest") * HS - Y0
tri_hero = grid_mesh("hero", (PX - CX) * S, (PY - CY) * S, HY)
# whole map at half resolution, minus the hero rectangle (kept one coarse quad of overlap, sunk a little)
st = 2
qx = np.arange(0, 2048, st, dtype=np.float64); qy = np.arange(0, 2048, st, dtype=np.float64)
QX, QY = np.meshgrid(qx, qy)
FY = Hn[::st, ::st] * HS - Y0
inside = (QX > hx0 + st) & (QX < hx1 - st) & (QY > hy0 + st) & (QY < hy1 - st)
skip = inside[:-1, :-1] & inside[1:, 1:] & inside[:-1, 1:] & inside[1:, :-1]
near_edge = (QX > hx0 - st) & (QX < hx1 + st) & (QY > hy0 - st) & (QY < hy1 + st)
FY = FY - 0.6 * near_edge
tri_far = grid_mesh("far", (QX - CX) * S, (QY - CY) * S, FY, skip)

# distant ranges from the other ambientCG terrains: big, low-detail silhouettes
backdrops = []
for k, (fn, cx, cz, size, hs, sink) in enumerate([
        ("Terrain001", -3000.0, -17500.0, 30000.0, 5200.0, 700.0),
        ("Terrain002", -19000.0, -6000.0, 30000.0, 4600.0, 800.0),
        ("Terrain005", 18500.0, -9000.0, 28000.0, 5000.0, 500.0)]):
    hmap = height(fn)[::4, ::4]
    n = hmap.shape[0]
    lin = (np.arange(n) / (n - 1) - 0.5) * size
    BX, BZ = np.meshgrid(lin + cx, lin + cz)
    edge = np.minimum(np.minimum(np.arange(n), n - 1 - np.arange(n))[:, None], np.minimum(np.arange(n), n - 1 - np.arange(n))[None, :]) / (n * 0.12)
    BY = hmap * hs * np.clip(edge, 0, 1) - sink - 250
    backdrops.append((f"range{k}", grid_mesh(f"range{k}", BX, BZ, BY)))

# ----------------------------------------------------------------------------- camera path
LOW = 9.6   # seconds: from here the camera is among the canopies
KEYS = [  # t, camera x, height above the (smoothed) ground, z; aim x, height above its ground, z
    (0.0, (-640, 36, 215), (-200, 48, 150)),      # on the western spur, looking out over the valley, sun behind
    (1.8, (-520, 15, 190), (-200, 16, 150)),
    (3.6, (-390, 13, 160), (-120, 6, 130)),       # skimming the slope as the valley opens
    (5.4, (-255, 20, 150), (0, 8, 60)),
    (7.2, (-120, 34, 185), (20, 12, 0)),          # banking left, toward the grove and the sun
    (8.8, (-15, 32, 165), (10, 12, -40)),
    (10.2, (35, 20, 115), (-10, 12, -60)),
    (11.5, (22, 9, 62), (-22, 12, -75)),          # down into the gap between the trees
    (12.9, (4, 5.4, 30), (-36, 11, -85)),
    (16.0, (-3.5, 4.4, 2), (-56, 17, -104)),
]


def catmull(ts, pts, t):
    pts = np.asarray(pts, float)
    i = int(np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 2))
    p0, p1, p2, p3 = pts[max(i - 1, 0)], pts[i], pts[i + 1], pts[min(i + 2, len(ts) - 1)]
    t0, t1, t2, t3 = ts[max(i - 1, 0)], ts[i], ts[i + 1], ts[min(i + 2, len(ts) - 1)]
    m1 = (p2 - p0) / max(t2 - t0, 1e-6) if i > 0 else (p2 - p1) / (t2 - t1)
    m2 = (p3 - p1) / max(t3 - t1, 1e-6) if i < len(ts) - 2 else (p2 - p1) / (t2 - t1)
    h = t2 - t1
    u = (t - t1) / h
    return (2 * u**3 - 3 * u**2 + 1) * p1 + (u**3 - 2 * u**2 + u) * h * m1 + (-2 * u**3 + 3 * u**2) * p2 + (u**3 - u**2) * h * m2


kt = [k[0] for k in KEYS]
times = np.arange(NF + 1) / FPS
cam = np.array([catmull(kt, [k[1] for k in KEYS], min(t, DUR)) for t in times])
aim = np.array([catmull(kt, [k[2] for k in KEYS], min(t, DUR)) for t in times])
gcam = ground(cam[:, 0], cam[:, 2])
cam[:, 1] += ndimage.gaussian_filter1d(gcam, 9.0, mode="nearest")     # follow the land without bobbing over every bump
aim[:, 1] += ndimage.gaussian_filter1d(ground(aim[:, 0], aim[:, 2]), 9.0, mode="nearest")
clear = cam[:, 1] - gcam
print("camera clearance min %.1f m at t=%.2f; clearance and speed (m, m/s) each second:" % (clear.min(), times[clear.argmin()]),
      [(round(float(clear[t * FPS]), 1), round(float(np.linalg.norm(cam[min(t * FPS + 1, NF)] - cam[t * FPS]) * FPS), 1)) for t in range(int(DUR))])
# bank into the turn: roll follows the turn rate of the heading, smoothed
head = np.unwrap(np.arctan2(aim[:, 0] - cam[:, 0], -(aim[:, 2] - cam[:, 2])))
rate = ndimage.gaussian_filter1d(np.gradient(head) * FPS, 10.0)
roll = np.clip(-rate * 0.55, -0.34, 0.34)
ROLL = np.c_[np.zeros(NF + 1), np.zeros(NF + 1), np.sin(roll / 2), np.cos(roll / 2)]

# ----------------------------------------------------------------------------- sun
# horizon profile from the end of the move, to keep the sun just above the ridge line
ex, ez = cam[-1, 0], cam[-1, 2]
ey = cam[-1, 1]
best = None
for az_deg in range(-60, 61, 5):
    az = np.radians(az_deg)
    dirx, dirz = np.sin(az), -np.cos(az)
    dd = np.arange(40, 6000, 20.0)
    el = np.degrees(np.arctan2(ground(ex + dirx * dd, ez + dirz * dd) - ey, dd)).max()
    if az_deg % 10 == 0:
        print("  horizon az %+d: %.1f deg" % (az_deg, el))
SUN_AZ, SUN_EL = np.radians([-50.0, 18.5])
sun_dir = np.array([np.cos(SUN_EL) * np.sin(SUN_AZ), np.sin(SUN_EL), -np.cos(SUN_EL) * np.cos(SUN_AZ)])


def quat_from_to(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); w = 1 + np.dot(a, b)
    q = np.array([v[0], v[1], v[2], w]); return (q / np.linalg.norm(q)).tolist()


sun_quat = quat_from_to(np.array([0, 0, -1.0]), -sun_dir)   # lights shine along local -Z
WIND = np.array([-6.6, 0.0, 6.2])         # blowing toward the camera and to the left

# ----------------------------------------------------------------------------- trees
man = json.load(open(os.path.join(HERE, "prepared/manifest.json")))
buffers.update(man["buffers"])
for lod in (0, 1, 2):
    g = man["geometry"][f"cherry_lod{lod}"]
    ib = man["buffers"][g["indices"]]
    for part, r in zip(("wood", "bloss"), g["material_ranges"]):
        nm = f"cherry{lod}_{part}_i"
        buffers[nm] = {"type": "u32", "file": ib["file"], "offset": ib["offset"] + 4 * r["start"], "count": r["count"]}
        geometry[f"cherry{lod}_{part}"] = {"attributes": g["attributes"], "indices": nm}
geometry["petal"] = man["geometry"]["petal"]
for k in range(4):
    gg = json.loads(json.dumps(man["geometry"][f"grass{k}"]))
    nv = man["buffers"][gg["attributes"]["POSITION"]]["count"]
    gg["attributes"]["NORMAL"] = put(f"grass{k}_up", np.tile(np.float32([0, 1, 0]), (nv, 1)), "vec3")   # shade tufts like the ground they stand on
    geometry[f"grass{k}"] = gg


def path_dist(x, z, t_from=0.0):
    c = cam[int(t_from * FPS):]
    d = np.hypot(x[:, None] - c[None, ::4, 0], z[:, None] - c[None, ::4, 2])
    return d.min(1)


def scatter(n_try, region, spacing, accept):
    """Dart throwing with a hash grid; region = (x0,x1,z0,z1)."""
    x = rng.uniform(region[0], region[1], n_try); z = rng.uniform(region[2], region[3], n_try)
    ok = accept(x, z)
    x, z = x[ok], z[ok]
    cell = {}
    keep = []
    gx = np.floor(x / spacing).astype(int); gz = np.floor(z / spacing).astype(int)
    for i in range(len(x)):
        good = True
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                for j in cell.get((gx[i] + a, gz[i] + b), ()):
                    if (x[i] - x[j]) ** 2 + (z[i] - z[j]) ** 2 < spacing * spacing:
                        good = False; break
                if not good: break
            if not good: break
        if good:
            cell.setdefault((gx[i], gz[i]), []).append(i); keep.append(i)
    return x[keep], z[keep]


def lowfreq(x, z, scale, seed):
    r = np.random.default_rng(seed)
    ph = r.uniform(0, 6.28, (6,)); kx = r.normal(0, 1 / scale, 6); kz = r.normal(0, 1 / scale, 6)
    return sum(np.sin(x * kx[i] + z * kz[i] + ph[i]) for i in range(6)) / 6


def corridor(x, z):
    """Lateral distance to the last stretch of the flight line (t >= 8.5 s), inf elsewhere."""
    c = cam[int(LOW * FPS):]
    d = np.hypot(x[:, None] - c[None, :, 0], z[:, None] - c[None, :, 2]).min(1)
    return d


TREE_K = 1.0
# 1. the gap: an irregular break in the grove along the final approach, canopies leaning in over it
c_end = cam[int((LOW + 0.4) * FPS):]
seg = np.cumsum(np.r_[0, np.linalg.norm(np.diff(c_end[:, [0, 2]], axis=0), axis=1)])
ext_dir = (c_end[-1, [0, 2]] - c_end[-8, [0, 2]]); ext_dir /= np.linalg.norm(ext_dir)
line = [c_end[np.searchsorted(seg, s)][[0, 2]] for s in np.arange(0, seg[-1], 4.0)]
line += [c_end[-1, [0, 2]] + ext_dir * s for s in np.arange(4, 300, 4.0)]
line = np.array(line)
tang = np.gradient(line, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True)
nrm = np.c_[-tang[:, 1], tang[:, 0]]


def thin(x, z, spacing):
    """Keep points in order while no earlier kept point is within its spacing."""
    spacing = np.broadcast_to(spacing, x.shape)
    cs = float(spacing.max())
    cell, keep = {}, []
    gx = np.floor(x / cs).astype(int); gz = np.floor(z / cs).astype(int)
    for i in range(len(x)):
        good = True
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                for j in cell.get((gx[i] + a, gz[i] + b), ()):
                    if (x[i] - x[j]) ** 2 + (z[i] - z[j]) ** 2 < min(spacing[i], spacing[j]) ** 2:
                        good = False; break
                if not good: break
            if not good: break
        if good:
            cell.setdefault((gx[i], gz[i]), []).append(i); keep.append(i)
    return np.array(keep, int)


n_gap = 170
gi = rng.integers(0, len(line), n_gap)
goff = np.where(rng.random(n_gap) < 0.5, -1, 1) * (6.5 + rng.gamma(2.0, 5.5, n_gap))
gp = line[gi] + nrm[gi] * goff[:, None] + tang[gi] * rng.normal(0, 2.0, (n_gap, 1))
kp = thin(gp[:, 0], gp[:, 1], 7.5)
av_x, av_z = gp[kp, 0], gp[kp, 1]
# 2. the grove: clumps of very different sizes with meadow between them, plus loners
ncl = int(520 * TREE_K)
ccx = rng.normal(0, 300, ncl * 3); ccz = rng.normal(-40, 430, ncl * 3)
okc = (np.abs(ccx) < 560) & (ccz > -1000) & (ccz < 950) & (lowfreq(ccx, ccz, 110, 5) > -0.12)
ccx, ccz = ccx[okc][:ncl], ccz[okc][:ncl]
csize = np.maximum(1, (rng.pareto(1.25, len(ccx)) * 5 + 2).astype(int)).clip(1, 60)
cspread = 5.0 + 4.2 * np.sqrt(csize) * rng.uniform(0.7, 1.4, len(ccx))
gx_ = np.repeat(ccx, csize) + rng.normal(0, 1, csize.sum()) * np.repeat(cspread, csize)
gz_ = np.repeat(ccz, csize) + rng.normal(0, 1, csize.sum()) * np.repeat(cspread, csize) * rng.uniform(0.6, 1.5)
spur = cam[:int(5.0 * FPS):6]
sp_i = rng.integers(0, len(spur), int(60 * TREE_K))
sp_c = spur[sp_i][:, [0, 2]] + rng.normal(0, 1, (len(sp_i), 2)) * 70
sp_n = rng.integers(2, 9, len(sp_i))
gx_ = np.r_[gx_, np.repeat(sp_c[:, 0], sp_n) + rng.normal(0, 13, sp_n.sum())]
gz_ = np.r_[gz_, np.repeat(sp_c[:, 1], sp_n) + rng.normal(0, 13, sp_n.sum())]
lone = int(700 * TREE_K)
gx_ = np.r_[gx_, rng.uniform(-560, 560, lone)]; gz_ = np.r_[gz_, rng.uniform(-1000, 950, lone)]
okg = (slope_at(gx_, gz_) < 0.42) & (corridor(gx_, gz_) > 7.0)
okg &= np.hypot(gx_[:, None] - av_x[None, :], gz_[:, None] - av_z[None, :]).min(1) > 7.0
gx_, gz_ = gx_[okg], gz_[okg]
kp = thin(gx_, gz_, rng.uniform(5.5, 11.0, len(gx_)))
gx_, gz_ = gx_[kp], gz_[kp]
# 3. woods across the wider map (coarse, far)
wx_, wz_ = scatter(int(60000 * TREE_K), (-1180, 5300, -2500, 3900), 19.0,
                   lambda x, z: (slope_at(x, z, 8.0) < 0.62) & ((np.abs(x) > 540) | (z < -980) | (z > 930)) & (lowfreq(x, z, 260, 9) + 0.5 * lowfreq(x, z, 90, 12) > -0.1))
def in_the_way(x, z, sc):
    """True where a tree of this scale would put its crown across the flight path."""
    gy = ground(x, z)
    hit = np.zeros(len(x), bool)
    for c in cam[::3]:
        hit |= (np.hypot(x - c[0], z - c[2]) < 9.0 * sc + 2.5) & (c[1] - gy < 19.5 * sc + 3.0)
    return hit


tx = np.r_[av_x, gx_, wx_]; tz = np.r_[av_z, gz_, wz_]
kind = np.r_[np.zeros(len(av_x)), np.ones(len(gx_)), 2 * np.ones(len(wx_))]
ty = ground(tx, tz) - 0.25
d_path = path_dist(tx, tz)
d_low = path_dist(tx, tz, LOW - 1.0)
# cherry where the grove is; dark green woods further out and higher up
pinkness = np.exp(-((tx / 330) ** 2 + ((tz + 60) / 520) ** 2)) + 0.35 * lowfreq(tx, tz, 200, 21)
pinkness = np.maximum(pinkness, 0.9 * np.exp(-(path_dist(tx, tz) / 110.0) ** 2))   # and along the whole flight line
is_cherry = (kind == 0) | ((kind == 1) & (pinkness + 0.25 * rng.random(len(tx)) > 0.36)) | ((kind == 2) & (lowfreq(tx, tz, 300, 33) > 0.42))
scale = np.where(kind == 0, rng.uniform(0.50, 0.78, len(tx)), np.clip(rng.lognormal(np.log(0.52), 0.28, len(tx)), 0.26, 0.9))
scale = np.where(is_cherry, scale, scale * rng.uniform(0.8, 1.25, len(tx)))
yaw = rng.uniform(0, 2 * np.pi, len(tx))
lod = np.where(d_low < 62, 0, np.where(d_path < 280, 1, 2))
T_TRANS = np.c_[tx, ty, tz].astype(np.float32)
T_ROT = np.c_[np.zeros_like(yaw), np.sin(yaw / 2), np.zeros_like(yaw), np.cos(yaw / 2)].astype(np.float32)
clear_ok = ~in_the_way(tx, tz, scale)
tx, tz, ty, kind, d_path, d_low, is_cherry, scale, yaw, lod = (a[clear_ok] for a in (tx, tz, ty, kind, d_path, d_low, is_cherry, scale, yaw, lod))
T_TRANS = np.c_[tx, ty, tz].astype(np.float32)
T_ROT = np.c_[np.zeros_like(yaw), np.sin(yaw / 2), np.zeros_like(yaw), np.cos(yaw / 2)].astype(np.float32)
T_SCALE = np.repeat(scale[:, None], 3, 1).astype(np.float32)
pal = np.array([[1.0, 1.0, 1.0], [1.04, 0.93, 0.96], [1.0, 0.86, 0.9], [1.05, 1.04, 1.02], [0.98, 0.9, 0.98]])
T_TINT = pal[rng.integers(0, len(pal), len(tx))] * rng.uniform(0.94, 1.04, (len(tx), 1))
gpal = np.array([[1.0, 1.0, 1.0], [0.82, 0.92, 0.9], [1.1, 1.05, 0.8], [0.7, 0.85, 0.95]])
T_TINT = np.where(is_cherry[:, None], T_TINT, gpal[rng.integers(0, len(gpal), len(tx))] * rng.uniform(0.9, 1.05, (len(tx), 1))).astype(np.float32)
# green trees: taller and narrower so they read as another species
T_SCALE = np.where(is_cherry[:, None], T_SCALE, T_SCALE * np.float32([0.72, 1.25, 0.72])).astype(np.float32)

nodes = []
tree_stats = {}


def tree_nodes(tag, mask, lodk, mats, pid_wood, pid_leaf):
    n = int(mask.sum())
    tree_stats[tag] = n
    if n == 0:
        return
    names = {k: put(f"{tag}_{k}", v[mask], ty) for k, v, ty in (("t", T_TRANS, "vec3"), ("r", T_ROT, "vec4"), ("s", T_SCALE, "vec3"), ("c", T_TINT, "vec3"))}
    inst = {"attributes": {"TRANSLATION": names["t"], "ROTATION": names["r"], "SCALE": names["s"], "tint": names["c"]}}
    nodes.append({"type": "mesh", "name": tag + "_wood", "geometry": f"cherry{lodk}_wood", "materials": [mats[0]], "pass_index": pid_wood,
                  "instances": {"attributes": {k: v for k, v in inst["attributes"].items() if k != "tint"}}})
    nodes.append({"type": "mesh", "name": tag + "_leaf", "geometry": f"cherry{lodk}_bloss", "materials": [mats[1]], "pass_index": pid_leaf, "instances": inst})


# the nearest cherry trees sway (displacement is evaluated per instance, so only a few can afford it)
NSWAY = 26
order = np.argsort(np.where(is_cherry & (lod == 0), path_dist(tx, tz, LOW + 1.5), 1e9))
swaying = np.zeros(len(tx), bool); swaying[order[:NSWAY]] = True
T_WL = np.c_[WIND[0] * np.cos(yaw) - WIND[2] * np.sin(yaw), rng.uniform(0, 1, len(tx)), WIND[0] * np.sin(yaw) + WIND[2] * np.cos(yaw)]
T_WL[:, [0, 2]] /= np.linalg.norm(WIND)
T_WL = T_WL.astype(np.float32)
for lk in (0, 1, 2):
    tree_nodes(f"cherry{lk}", is_cherry & (lod == lk) & ~swaying, lk, ("bark", "blossom"), 3, 4)
    tree_nodes(f"green{lk}", ~is_cherry & (lod == lk), 2 if lk else 1, ("bark", "foliage"), 3, 4)
if NSWAY:
    tree_nodes("cherrysway", swaying, 0, ("bark_sway", "blossom_sway"), 3, 4)
    wl = put("cherrysway_wl", T_WL[swaying], "vec3")
    for n in nodes[-2:]:
        n["instances"]["attributes"]["wind_local"] = wl

# ----------------------------------------------------------------------------- petals
# Most petals ride authored flows (shaders/petals_sim.slang): ribbons out of the crowns, rising
# whirls, and gusts timed against the camera. A minority scatter loose; a few float past up high.
PK = 1.0
canopy = np.frombuffer(open(os.path.join(HERE, "prepared/geo.bin"), "rb").read(), dtype=np.float32,
                       count=3 * man["buffers"]["cherry_canopy_pts"]["count"], offset=man["buffers"]["cherry_canopy_pts"]["offset"]).reshape(-1, 3)
ch = np.flatnonzero(is_cherry & (kind < 2))
wdir = WIND / np.linalg.norm(WIND)
sidev = np.array([-wdir[2], 0, wdir[0]])
UPV = np.array([0.0, 1.0, 0.0])
rel = T_TRANS[ch][:, [0, 2]]
wgt = 1.0 / (1.0 + (path_dist(rel[:, 0] + wdir[0] * 45, rel[:, 1] + wdir[2] * 45, LOW) / 70.0) ** 2) + 0.05
wgt /= wgt.sum()
wgt_wide = np.exp(-(np.hypot(rel[:, 0], rel[:, 1] + 40) / 300.0) ** 2) + 0.02
wgt_wide /= wgt_wide.sum()
NPTS = 24
flows, P_PAR, P_EXT, P_HOME = [], [], [], []


def view(t):
    """Camera position with its forward, right and up at time t."""
    i = int(round(t * FPS))
    f = aim[i] - cam[i]; f = f / np.linalg.norm(f)
    r = np.cross(f, UPV); r = r / np.linalg.norm(r)
    return cam[i], f, r, np.cross(r, f)


def add_flow(pts, rad, speed, n, twist=6.0, swirl=0.8, flat=1.0, packets=(), loose=0.25, hole=0.0,
             spread=0.5, wave=0.0, waves=2.0, arms=0, pitch=0.0, shear=1.0):
    """An authored flow: a curve with a radius along it, carrying n petals at `speed` m/s.
    flat < 1 squashes the tube into a ribbon; twist turns that ribbon along its length; swirl is
    how fast petals circle the axis (shear 1: inner petals faster, like a vortex; 0: rigid).
    packets are batches (place along the flow, time it is there, spread); `loose` is the share
    riding evenly instead. hole keeps the axis clear. spread is the range of individual speeds,
    so a stream is never one uniform conveyor. wave (metres) whips the whole flow sideways with
    `waves` crests along it. arms gathers the petals into that many spiral arms of `pitch` radians."""
    pts = np.asarray(pts, float).copy()
    pts[:, 1] = np.maximum(pts[:, 1], ground(pts[:, 0], pts[:, 2]) + 0.35)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.linspace(0, seg[-1], NPTS - 2)
    body = np.c_[CubicSpline(seg, pts, axis=0)(s), np.interp(s, np.linspace(0, seg[-1], len(rad)), rad)]
    ctrl = np.r_[[2 * body[0] - body[1]], body, [2 * body[-1] - body[-2]]]
    ctrl[:, 3] = np.maximum(ctrl[:, 3], 0.05)
    travel = speed / seg[-1]
    n = int(n * PK)
    u0 = rng.random(n)
    seed = rng.random(n)
    if packets:
        pk = np.array(packets, float)[rng.integers(0, len(packets), n)]
        # a petal's own speed factor is known, so each one is placed to arrive with its batch
        own = travel * (1.0 + (seed - 0.5) * spread)
        u0 = np.where(rng.random(n) >= loose, (pk[:, 0] - own * pk[:, 1] + rng.normal(0, 1, n) * pk[:, 2]) % 1.0, u0)
    r01 = rng.uniform(hole, 1, n)
    ang = rng.uniform(0, 2 * np.pi, n)
    if arms:
        ang = rng.integers(0, arms, n) * (2 * np.pi / arms) + rng.normal(0, 0.28, n) + pitch * np.sqrt(r01)
    P_PAR.append(np.c_[np.full(n, len(flows)), u0, ang, r01])
    P_EXT.append(np.c_[rng.uniform(1.1, 1.9, n), np.ones(n), seed, np.zeros(n)])
    P_HOME.append(np.tile(body[0, :3], (n, 1)))
    flows.append((ctrl, [travel, twist, swirl, flat], [spread, wave, waves, shear]))


# ribbons: sixteen long streams leaving a crown and snaking downwind over the grove
for st in T_TRANS[rng.choice(ch, 16, replace=False, p=wgt_wide)]:
    s = np.arange(0, rng.uniform(300, 420), 20.0)
    ph = rng.uniform(0, 6.28, 2)
    off = rng.uniform(14, 34) * np.sin(s / rng.uniform(70, 120) + ph[0]) * np.minimum(s / 60, 1)
    x = st[0] + wdir[0] * s + sidev[0] * off
    z = st[2] + wdir[2] * s + sidev[2] * off
    y = ground(x, z) + 8 + rng.uniform(1.5, 6.0) * (1 - np.exp(-s / 70)) + 2.0 * np.sin(s / 95 + ph[1])   # skimming the crowns, never up in the sky
    add_flow(np.c_[x, y, z], [4.5, 2.2, 2.6, 3.2, 3.8], speed=rng.uniform(22, 32), n=12000, twist=rng.uniform(8, 14), swirl=1.6, flat=0.24,
             packets=[((j + rng.random() * 0.5) / 6, 0.0, 0.03) for j in range(6)], loose=0.2,
             wave=rng.uniform(5.0, 9.0), waves=rng.uniform(2.0, 3.5), arms=2, pitch=1.2)
# three streams staged against the opening: one racing down the spur beside the camera, one
# gust across its nose, one arcing along the inside of the banking turn
i0, i1 = int(0.2 * FPS), int(6.4 * FPS)
side_of = np.cross(np.gradient(cam, axis=0), UPV); side_of /= np.linalg.norm(side_of, axis=1, keepdims=True)
k = np.arange(i0, i1, 8)
pts = cam[k] + side_of[k] * (11 + 4 * np.sin(k * 0.05))[:, None]
pts[:, 1] = cam[k, 1] - 5.5 + 2.0 * np.sin(k * 0.07)
add_flow(pts, [1.6, 2.2, 1.8, 2.4, 1.6], speed=44, n=16000, twist=12, swirl=2.6, flat=0.3,
         packets=[((j + 0.2) / 6, 0.0, 0.04) for j in range(6)], loose=0.15, wave=2.2, waves=5.0, arms=2, pitch=1.0)
c, f, r, u_ = view(4.4)
add_flow([c + f * 60 - r * 46 - u_ * 2, c + f * 52 - r * 22 - u_ * 4, c + f * 46 - u_ * 6, c + f * 44 + r * 22 - u_ * 8, c + f * 46 + r * 46 - u_ * 8],
         [1.6, 2.6, 3.0, 2.2], speed=38, n=11000, twist=7, swirl=2.4, flat=0.35, packets=[(0.5, 4.3, 0.07)], loose=0.08, wave=2.5, waves=2.0, arms=3, pitch=1.4)
k = np.arange(int(6.2 * FPS), int(10.4 * FPS), 8)
pts = cam[k] - side_of[k] * 16 + np.gradient(cam, axis=0)[k] * FPS * 0.6
pts[:, 1] = cam[k, 1] - 9 + 3 * np.sin(k * 0.06)
add_flow(pts, [2.0, 3.0, 2.4, 3.0, 2.0], speed=38, n=16000, twist=10, swirl=2.6, flat=0.3,
         packets=[((j + 0.5) / 5, 0.0, 0.05) for j in range(5)], loose=0.15, wave=3.0, waves=3.0, arms=2, pitch=1.2)
# whirls and funnels: columns of petals spiralling up out of the grove, leaning with the wind.
# Funnels open wide with spiral arms; the flight passes through the rim of one at about 5 s.
cE, fE, rE, uE = view(15.0)
c12, f12, r12, u12 = view(12.3)
c14, f14, r14, u14 = view(14.6)
columns = [  # x, z, kind
    (-150, 70, "whirl"), (70, 10, "whirl"), (140, 150, "whirl"),
    (-60, 235, "funnel"), (-230, 140, "funnel"), (30, -120, "funnel"), (-330, 60, "funnel"),
    (*(cE + fE * 42 - rE * 15)[[0, 2]], "near"), (*(cE + fE * 75 + rE * 26)[[0, 2]], "near"),
    (*(c12 + f12 * 15 + r12 * 9)[[0, 2]], "close"), (*(c14 + f14 * 17 - r14 * 8.5)[[0, 2]], "close"),
]
for k, (bx, bz, sort) in enumerate(columns):
    top = {"whirl": rng.uniform(17, 22), "funnel": rng.uniform(14, 18), "near": 18, "close": 12}[sort]   # no taller than the trees and a bit
    h = np.linspace(0, top, 10)
    lean = 0.25 if sort in ("funnel", "close") else 0.45
    pts = np.c_[bx + wdir[0] * lean * h + 2.5 * np.sin(h / 9 + k), ground(bx, bz) + 0.3 + h, bz + wdir[2] * lean * h + 2.5 * np.cos(h / 11 + k)]
    if sort == "funnel":
        add_flow(pts, [1.5, 5.0, 11.0, 18.0, 24.0], speed=3.0, n=15000, twist=0, swirl=1.25, flat=1.0, loose=1.0,
                 spread=0.8, arms=3, pitch=4.2, shear=0.0)
    elif sort == "close":
        add_flow(pts, [0.4, 1.0, 1.8, 2.8, 3.6], speed=5.0, n=4500, twist=0, swirl=4.2, flat=1.0, loose=1.0,
                 spread=0.8, arms=3, pitch=3.0, shear=0.25)
    else:
        add_flow(pts, [0.5, 1.2, 2.2, 3.4, 4.6] if sort == "near" else [0.7, 1.6, 3.2, 5.5, 8.0], speed=8.0, n=5000 if sort == "near" else 7000,
                 twist=10, swirl=5.0, flat=1.0, loose=1.0, arms=2, pitch=2.5, shear=0.5)
# the tunnel: a spiral of petals around the flight line that the camera flies through
add_flow(cam[int(12.9 * FPS):int(10.6 * FPS):-6] - np.array([0, 0.4, 0]), [3.6, 3.1, 2.8, 3.0, 3.5], speed=15, n=9000,
         twist=0, swirl=3.4, flat=1.0, loose=1.0, hole=0.32, spread=0.9, arms=4, pitch=2.2, shear=0.0)
# two gusts across the lens, each a batch timed to cross just ahead of the camera
c, f, r, u_ = view(11.4)
add_flow([c + f * 26 + r * 22 + u_ * 11, c + f * 20 + r * 9 + u_ * 5, c + f * 15 + u_ * 1.5, c + f * 12 - r * 9 + u_ * 1.0,
          c + f * 12 - r * 22 + u_ * 4, c + f * 16 - r * 34 + u_ * 9], [1.0, 1.8, 2.2, 1.6], speed=26, n=9000,
         twist=7, swirl=3.0, flat=0.4, packets=[(0.45, 11.4, 0.07)], loose=0.1, wave=1.6, waves=2.0, arms=3, pitch=1.5)
c, f, r, u_ = view(12.7)
add_flow([c + f * 10 - r * 14 - u_ * 2.5, c + f * 9 - r * 5 - u_ * 1, c + f * 8 + r * 2 + u_ * 1, c + f * 9 + r * 9 + u_ * 3.5,
          c + f * 13 + r * 18 + u_ * 7], [0.8, 1.5, 1.2], speed=19, n=6500,
         twist=6, swirl=3.2, flat=0.45, packets=[(0.5, 12.9, 0.09)], loose=0.1, wave=1.0, waves=1.5, arms=3, pitch=1.5)
# a curl lifting off the ground and spiralling up in the last seconds
c, f, r, u_ = view(15.0)
a = np.linspace(0, 2.3 * np.pi, 16)
rr = 9.5 - a * 0.95
pts = (c + f * 26 - r * 2)[None] + r[None] * (np.cos(a) * rr)[:, None] + f[None] * (np.sin(a) * rr * 0.7)[:, None]
pts[:, 1] = ground(pts[:, 0], pts[:, 2]) + 0.4 + a * 1.25
add_flow(pts, [0.6, 1.2, 1.6, 1.2, 0.8], speed=12, n=11000, twist=7, swirl=2.8, flat=0.5,
         packets=[(0.35, 14.0, 0.1), (0.35, 15.4, 0.1)], loose=0.3, wave=0.8, waves=2.0, arms=2, pitch=1.4)
# a river of petals running down the gap toward the lens, just overhead
ext3 = np.array([ext_dir[0], 0.0, ext_dir[1]])
pts = np.r_[[cam[-1] + ext3 * d for d in (90, 60, 30)], cam[NF:int(10.0 * FPS):-12]]
k = np.arange(len(pts))
pts = pts + sidev[None] * (3.0 * np.sin(k * 0.8))[:, None]
pts[:, 1] = ground(pts[:, 0], pts[:, 2]) + 7.5 + 1.4 * np.sin(k * 0.6)
add_flow(pts, [2.0, 2.4, 2.0], speed=20, n=20000, twist=11, swirl=2.0, flat=0.22,
         packets=[((j + 0.3) / 7, 0.0, 0.03) for j in range(7)], loose=0.2, wave=2.0, waves=4.0, arms=2, pitch=1.2)
n_flow = sum(len(p) for p in P_PAR)
# a few petals float gently in front of the high camera in the opening, so the texture far below
# reads as petals. They nearly keep pace with it and are the only petals up in the air there.
nf = int(70 * PK)
tp = rng.uniform(0.4, LOW, nf)
ip = (tp * FPS).astype(int)
camv = np.gradient(cam, axis=0)[ip] * FPS
fo = aim[ip] - cam[ip]; fo /= np.linalg.norm(fo, axis=1, keepdims=True)
ro = np.cross(fo, UPV); ro /= np.linalg.norm(ro, axis=1, keepdims=True)
uo = np.cross(ro, fo)
dp = rng.uniform(3.0, 10.0, nf)
front = cam[ip] + fo * dp[:, None] + ro * (rng.uniform(-0.8, 0.8, nf) * dp * 0.75)[:, None] + uo * (rng.uniform(-0.7, 0.7, nf) * dp * 0.42)[:, None]
vel = camv * rng.uniform(0.93, 0.995, nf)[:, None] + UPV[None] * rng.uniform(-0.3, 0.3, nf)[:, None]
P_HOME.append(front - vel * tp[:, None])
P_PAR.append(np.c_[vel, rng.uniform(0.3, 0.6, nf)])
P_EXT.append(np.c_[rng.uniform(1.5, 2.3, nf), np.full(nf, 2.0), rng.random(nf), rng.uniform(0.5, 1.2, nf)])
# lingerers: a few petals in the finale that nearly keep pace with the camera, swaying and turning
# slowly a few metres from the lens, so the eye has something to rest on while the streams tear past
nl2 = int(300 * PK)
tr = rng.uniform(10.6, 15.9, nl2)
ir = (tr * FPS).astype(int)
camvel = np.gradient(cam, axis=0)[ir] * FPS
fv = aim[ir] - cam[ir]; fv /= np.linalg.norm(fv, axis=1, keepdims=True)
rv = np.cross(fv, UPV); rv /= np.linalg.norm(rv, axis=1, keepdims=True)
uv_ = np.cross(rv, fv)
dep = rng.uniform(2.2, 7.5, nl2)
there = cam[ir] + fv * dep[:, None] + rv * (rng.uniform(-0.8, 0.8, nl2) * dep * 0.75)[:, None] + uv_ * (rng.uniform(-0.75, 0.75, nl2) * dep * 0.42)[:, None]
vel = camvel * rng.uniform(0.55, 0.93, nl2)[:, None] + WIND[None] * 0.06 + UPV[None] * rng.uniform(-0.45, -0.1, nl2)[:, None]
P_HOME.append(there - vel * tr[:, None])
P_PAR.append(np.c_[vel, rng.uniform(0.25, 0.5, nl2)])
P_EXT.append(np.c_[rng.uniform(1.5, 2.3, nl2), np.full(nl2, 2.0), rng.random(nl2), rng.uniform(0.5, 1.3, nl2)])
# loose petals: torn from the crowns in sheets as gust fronts cross the grove
nl = int(60000 * PK)
pick = np.r_[rng.choice(ch, int(nl * 0.6), p=wgt), rng.choice(ch, nl - int(nl * 0.6), p=wgt_wide)]
cp = canopy[rng.integers(0, len(canopy), nl)] * T_SCALE[pick]
cyaw = yaw[pick]
home = np.c_[T_TRANS[pick, 0] + cp[:, 0] * np.cos(cyaw) + cp[:, 2] * np.sin(cyaw), T_TRANS[pick, 1] + cp[:, 1],
             T_TRANS[pick, 2] - cp[:, 0] * np.sin(cyaw) + cp[:, 2] * np.cos(cyaw)]
LIFE = 12.0
front = (home[:, 0] * wdir[0] + home[:, 2] * wdir[2]) / 11.0
phase = np.where(rng.random(nl) < 0.6, -front + rng.choice([0.0, 4.0, 8.0], nl) + rng.normal(0, 0.9, nl), rng.uniform(0, LIFE, nl))
P_HOME.append(home)
P_PAR.append(np.c_[phase, rng.uniform(0.0, 1.0, nl) ** 1.5 * 1.5, np.zeros(nl), np.zeros(nl)])
P_EXT.append(np.c_[rng.uniform(1.1, 1.9, nl), np.zeros(nl), rng.random(nl), np.zeros(nl)])
HOME, PARAM, EXTRA = (np.concatenate(a).astype(np.float32) for a in (P_HOME, P_PAR, P_EXT))
NP = len(HOME)
ppal = np.array([[1.0, 1.0, 1.0], [1.0, 0.9, 0.94], [1.02, 0.82, 0.88], [1.04, 1.04, 1.0]])
PTINT = ppal[rng.integers(0, len(ppal), NP)].astype(np.float32)
put("p_home", HOME, "vec3"); put("p_param", PARAM, "vec4"); put("p_extra", EXTRA, "vec4"); put("p_tint", PTINT, "vec3")
put("p_flow", np.concatenate([c for c, _, _ in flows]).astype(np.float32), "vec4")
put("p_flowpar", np.array([p for _, p, _ in flows], np.float32), "vec4")
put("p_flowq", np.array([q for _, _, q in flows], np.float32), "vec4")
put("p_t", HOME, "vec3"); put("p_r", np.tile(np.float32([0, 0, 0, 1]), (NP, 1)), "vec4"); put("p_s", np.full((NP, 3), 1e-4, np.float32), "vec3")
HW = 256
hcell = 1400.0 / (HW - 1)
hxs = -700 + np.arange(HW) * hcell; hzs = -760 + np.arange(HW) * hcell
HXg, HZg = np.meshgrid(hxs, hzs)
put("p_height", ground(HXg, HZg).astype(np.float32).reshape(-1), "f32")
nodes.append({"type": "mesh", "name": "petals", "geometry": "petal", "materials": ["petal"], "pass_index": 5,
              "instances": {"attributes": {"TRANSLATION": "p_t", "ROTATION": "p_r", "SCALE": "p_s", "tint": "p_tint"}}})

# ----------------------------------------------------------------------------- grass tufts
NG = 260000
grass_programs, grass_materials = {}, {}
if NG:
    cpath = np.r_[cam[int(LOW * FPS):, [0, 2]], line[len(line) // 3:]]
    ci2 = rng.integers(0, len(cpath), NG * 2)
    off = rng.normal(0, 1, (NG * 2, 2)) * np.float32([22, 22]) + rng.normal(0, 1, (NG * 2, 2)) * 3
    gxz = cpath[ci2] + off
    dtree, _ = cKDTree(np.column_stack((av_x, av_z))).query(gxz)
    gxz = gxz[dtree > 0.9][:NG]
    NG = len(gxz)
    gy = ground(gxz[:, 0], gxz[:, 1])
    gyaw = rng.uniform(0, 6.283, NG)
    gsc = rng.uniform(4.5, 9.0, NG)
    gtint = np.array([[1, 1, 1], [0.92, 1.0, 0.9], [1.08, 1.04, 0.86], [0.86, 0.96, 1.0]])[rng.integers(0, 4, NG)] * rng.uniform(0.92, 1.06, (NG, 1))
    var = rng.integers(0, 4, NG)
    for k in range(4):
        m = var == k
        n = int(m.sum())
        put(f"g{k}_t", np.c_[gxz[m, 0], gy[m] - 0.03, gxz[m, 1]].astype(np.float32), "vec3")
        put(f"g{k}_s", (gsc[m, None] * np.float32([1, rng.uniform(0.8, 1.3), 1])).astype(np.float32), "vec3")
        put(f"g{k}_r", np.tile(np.float32([0, 0, 0, 1]), (n, 1)), "vec4")
        put(f"g{k}_c", gtint[m].astype(np.float32), "vec3")
        put(f"g{k}_b", np.c_[gxz[m, 0], gxz[m, 1], gyaw[m], rng.random(n)].astype(np.float32), "vec4")
        grass_programs[f"grass_wind{k}"] = {"file": "shaders/grass_wind.slang", "schedule": "frame", "dispatch": n}
        grass_materials[f"grass_wind{k}"] = {"program": f"grass_wind{k}", "inputs": {
            "wind": WIND.tolist(), "base": {"buffer": f"g{k}_b"}, "rotation": {"buffer": f"g{k}_r"}}}
        nodes.append({"type": "mesh", "name": f"grass{k}", "geometry": f"grass{k}", "materials": ["grass"], "pass_index": 6, "visible_shadow": False,
                      "instances": {"attributes": {"TRANSLATION": f"g{k}_t", "ROTATION": f"g{k}_r", "SCALE": f"g{k}_s", "tint": f"g{k}_c"}}})

# ----------------------------------------------------------------------------- colours


def lin(hexs):
    h = hexs.lstrip("#")
    c = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).round(4).tolist()


SUN_E = 3.0
SUN_COL = lin("#FFD29A")
sun_k = float(np.dot(np.array(SUN_COL) * SUN_E / np.pi, [0.2126, 0.7152, 0.0722])) * 0.5
sd = sun_dir.round(5).tolist()
common = {"sun_dir": sd, "sun_k": sun_k}
materials = {
    "terrain": {"program": "terrain", "inputs": {**common, "wind": WIND.tolist(),
                "grass_lit": lin("#CFCB68"), "grass_mid": lin("#98B85C"), "grass_shade": lin("#3C6D66"),
                "rock_lit": lin("#F0CE96"), "rock_shade": lin("#7C7694"), "petal_tint": lin("#F6C3D2"),
                "grove": [0.0, -40.0, 330.0], "detail": 1.0}},
    "terrain_far": {"program": "terrain", "inputs": {**common, "wind": WIND.tolist(),
                    "grass_lit": lin("#D8C766"), "grass_mid": lin("#98AE5A"), "grass_shade": lin("#3E6C69"),
                    "rock_lit": lin("#F0CE96"), "rock_shade": lin("#7C7694"), "petal_tint": lin("#F6C3D2"),
                    "grove": [0.0, -40.0, 330.0], "detail": 0.0}},
    "range": {"program": "terrain", "inputs": {**common, "wind": WIND.tolist(),
              "grass_lit": lin("#DCC98E"), "grass_mid": lin("#A9AC86"), "grass_shade": lin("#66789E"),
              "rock_lit": lin("#F6DDB0"), "rock_shade": lin("#857FAA"), "petal_tint": lin("#F6C3D2"),
              "grove": [0.0, -40.0, 1.0], "detail": 0.0}},
    "blossom": {"program": "blossom", "inputs": {"sun_dir": sd, "atlas": {"image": "blossom_atlas"}, "wind": WIND.tolist(),
                "lit_col": lin("#FFE0CF"), "glow_col": lin("#FFC2C2"), "mid_col": lin("#F29BB2"), "shade_col": lin("#BE6F9C"), "deep_col": lin("#85508A"),
                "tint": {"attribute": "tint"}}},
    "foliage": {"program": "blossom", "inputs": {"sun_dir": sd, "atlas": {"image": "blossom_atlas"}, "wind": WIND.tolist(),
                "lit_col": lin("#B9BE58"), "glow_col": lin("#86A64E"), "mid_col": lin("#4F8C58"), "shade_col": lin("#3A7A5E"), "deep_col": lin("#33695A"),
                "tint": {"attribute": "tint"}}},
    "bark": {"program": "bark", "inputs": {**common, "bark": {"image": "bark"}, "lit_col": lin("#C07C52"), "shade_col": lin("#523645")}},
    "petal": {"program": "petal", "double_sided": True, "inputs": {"sun_dir": sd, "lit_col": lin("#FFF1E2"), "glow_col": lin("#FFCDD0"), "shade_col": lin("#C285B0"),
              "tint": {"attribute": "tint"}}},
    "petal_wind": {"program": "petals_sim", "inputs": {"home": {"buffer": "p_home"},
        "param": {"buffer": "p_param"},
        "extra": {"buffer": "p_extra"},
        "flow": {"buffer": "p_flow"},
        "flowpar": {"buffer": "p_flowpar"},
        "flowq": {"buffer": "p_flowq"},
        "height": {"buffer": "p_height"},
        "translation": {"buffer": "p_t"},
        "rotation": {"buffer": "p_r"},
        "scale": {"buffer": "p_s"},
        "wind": WIND.tolist(), "cam": cam[0].tolist(), "life": LIFE,
                   "px_rad": float(2 * np.arctan(18.0 / 24.0) / RESOLUTION[0]), "min_px": 1.7,
                   "hmap": [float(hxs[0]), float(hzs[0]), float(hcell)], "hmap_w": float(HW), "flow_pts": float(NPTS),
                   "home": {"buffer": "p_home"}, "param": {"buffer": "p_param"}, "extra": {"buffer": "p_extra"},
                   "flow": {"buffer": "p_flow"}, "flowpar": {"buffer": "p_flowpar"}, "flowq": {"buffer": "p_flowq"},
                   "height": {"buffer": "p_height"}, "translation": {"buffer": "p_t"},
                   "rotation": {"buffer": "p_r"}, "scale": {"buffer": "p_s"}}},
}
programs = {n: {"file": f"shaders/{n}.slang"} for n in ("terrain", "blossom", "bark", "petal", "sky", "comp_ink")}
SWAY = """float3 displace(DisplacementContext ctx, Inputs inputs) {
    float3 p = ctx.POSITION;
    float h = saturate(p.y / 18.);
    float t = ctx.time;
    float gust = sin(t * 1.7 + p.x * .21 + p.z * .17) + .5 * sin(t * 3.1 + p.z * .4);
    float3 bend = read_attribute(inputs.wind_local, ctx) * (.20 * h * h * (1.2 + gust));
    float3 flutter = float3(sin(t * 9. + p.y * 3.1 + p.x * 2.3), sin(t * 7.3 + p.x * 2.9), sin(t * 8.1 + p.z * 2.7 + p.y)) * FLUTTER;
    return bend + flutter;
}
"""
for base, flutter in (("blossom", ".035"), ("bark", "0.")) if NSWAY else ():
    m = json.loads(json.dumps(materials[base])); m["program"] = base + "_sway"; m["inputs"]["wind_local"] = {"attribute": "wind_local"}
    materials[base + "_sway"] = m
    src = open(os.path.join(HERE, f"shaders/{base}.slang")).read()
    i, j = src.index("};", src.index("struct Inputs")), src.index("Closure surface(")
    with open(os.path.join(HERE, f"shaders/{base}_sway.slang"), "w") as f:
        f.write(src[:i] + "    Attribute<float3> wind_local;\n" + src[i:j] + SWAY.replace("FLUTTER", flutter) + src[j:])
    programs[base + "_sway"] = {"file": f"shaders/{base}_sway.slang"}
programs.update(grass_programs)
programs.update({n: {"file": f"shaders/{n}.slang"} for n in ("grass", "comp_shaftsrc", "comp_shafts", "comp_merge", "comp_bright", "comp_blur", "comp_finish")})
programs["petals_sim"] = {"file": "shaders/petals_sim.slang", "schedule": "frame", "dispatch": NP}
images = {"blossom_atlas": {"file": "prepared/blossom_atlas.png"}, "bark": {"file": "prepared/bark_diff.jpg"},
          "grass_blades": {"file": "prepared/grass_diff.png"}}
materials.update(grass_materials)
materials["grass"] = {"program": "grass", "double_sided": True, "inputs": {"sun_dir": sd, "blades": {"image": "grass_blades"}, "wind": WIND.tolist(),
                      "lit_col": lin("#E6D56C"), "mid_col": lin("#A9BC5A"), "shade_col": lin("#3A6F64"), "tint": {"attribute": "tint"}}}

nodes += [
    {"type": "mesh", "name": "hero_ground", "geometry": "hero", "materials": ["terrain"], "pass_index": 1},
    {"type": "mesh", "name": "far_ground", "geometry": "far", "materials": ["terrain_far"], "pass_index": 2},
    {"type": "node", "name": "aim", "translation": aim[0].tolist()},
    {"type": "camera", "name": "cam", "translation": cam[0].tolist(), "target": "aim",
     "material": {"program": "std/camera", "inputs": {"lens": 24, "sensor_width": 36, "clip_start": 0.15, "clip_end": 80000}}},
    {"type": "light", "name": "sun", "shape": "sun", "energy": SUN_E, "color": SUN_COL, "angle": 0.006, "rotation": sun_quat},
    {"type": "light", "name": "sky", "shape": "environment", "energy": 1.0, "material": {"program": "sky", "inputs": {
        "sun_dir": sd, "zenith": lin("#5E86BE"), "mid": lin("#E9C7A8"), "horizon": lin("#FFC06E"), "glow": lin("#FFDD8C"),
        "cloud_lit": lin("#FFE7B4"), "cloud_mid": lin("#F6A07E"), "cloud_shade": lin("#9580B2")}}},
]
for name, _ in backdrops:
    nodes.append({"type": "mesh", "name": name, "geometry": name, "materials": ["range"], "pass_index": 2})

materials["ink"] = {"program": "comp_ink", "inputs": {
    "depth": {"channel": "depth"}, "normal": {"channel": "view_normal"}, "ids": {"channel": "object_index"},
    "ink": lin("#3A2233"), "haze_warm": lin("#FFC484"), "haze_cool": lin("#A3AAC2"), "sun_dir": sd, "cam": cam[0].tolist(),
    "density": 0.00045, "aerial": 0.00003, "haze_base": float(ground(cam[0, 0], cam[0, 2])) - 40.0, "haze_top": 260.0, "width": 1.0}}
blur = lambda d, r: {"program": "comp_blur", "inputs": {"dir": d, "radius": r}}
comp = [{"name": "ink", "material": "ink"}]
comp += [
        {"name": "shaftsrc", "resolution": 0.5, "material": {"program": "comp_shaftsrc", "inputs": {"depth": {"channel": "depth"}, "sun_dir": sd}}},
        {"name": "shafts", "resolution": 0.5, "material": {"program": "comp_shafts", "inputs": {"src": {"step": "shaftsrc"}, "sun_dir": sd}}},
        {"name": "merged", "material": {"program": "comp_merge", "inputs": {"picture": {"step": "ink"}, "shafts": {"step": "shafts"},
                                                                         "shaft_col": lin("#FFD688"), "shaft_gain": 3.0}}},
        {"name": "bright", "resolution": 0.25, "material": {"program": "comp_bright", "inputs": {"threshold": 0.9}}},
        {"name": "glow_h", "resolution": 0.25, "material": blur([1, 0], 5.0)},
        {"name": "glow_s", "resolution": 0.25, "material": blur([0, 1], 5.0)},
        {"name": "gloww_h", "resolution": 0.125, "material": blur([1, 0], 8.0)},
        {"name": "glow_w", "resolution": 0.125, "material": blur([0, 1], 8.0)},
        {"name": "finish", "material": {"program": "comp_finish", "inputs": {"picture": {"step": "merged"}, "glow_small": {"step": "glow_s"}, "glow_wide": {"step": "glow_w"}}}},
    ]


def track(path, values):
    return {"path": path, "keys": [[round(float(t), 6), [round(float(x), 4) for x in v]] for t, v in zip(times, values)]}


scene = {
    "version": 2,
    "render": {"resolution": RESOLUTION, "fps": FPS, "duration": DUR, "camera": "cam"},
    "composition": {"space": "3d", "view": {"program": "std/standard"}, "compositor": comp},
    "buffers": buffers, "geometry": geometry, "images": images, "programs": programs, "materials": materials, "nodes": nodes,
    "animation": [{"tracks": [track(["nodes", "cam", "translation"], cam), track(["nodes", "aim", "translation"], aim), track(["nodes", "cam", "rotation"], ROLL),
                              track(["materials", "petal_wind", "inputs", "cam"], cam), track(["materials", "ink", "inputs", "cam"], cam)]}],
}
data.close()
json.dump(scene, open(os.path.join(HERE, "scene.json"), "w"))
tri = {"hero": tri_hero, "far": tri_far, **dict(backdrops)}
inst_tris = sum(tree_stats.get(f"{sp}{lk}", 0) * man["info"][f"cherry_lod{max(lk, 1) if sp == 'green' else lk}"]["tris"] for sp in ("cherry", "green") for lk in (0, 1, 2))
print("terrain tris", tri)
print("trees", tree_stats, "instanced tris %.1fM" % (inst_tris / 1e6))
print("petals", NP, "in flows", n_flow, "flows", len(flows), "data.bin %.0f MB" % (os.path.getsize(os.path.join(HERE, "data.bin")) / 1e6))
print("sun dir", sd, "wind", WIND.tolist())
