"""Shared pieces of the Toro shots: the two kits (set.bin and toro.bin), the floating-lantern procession and its
drift, fireflies, the moon, and the light rigs. shots.py builds the seven shots from these."""
import math
import numpy as np
import toro as TR
import setpiece as SP
from common import light, track, r6, Rx, Ry, Rz, quat

MOON = np.array([-0.95, 0.20, -0.18]) / np.linalg.norm([-0.95, 0.20, -0.18])   # direction to the moon: low, upstream over the river


# ------------------------------------------------------------------ the procession of floating lanterns
def procession(n=44, seed=4, x0=-9.0, x1=9.0, z0=-2.3, z1=-0.95):
    """Lanterns scattered along a lane, none within 0.45 m of another now or after ten seconds of drifting."""
    rng = np.random.default_rng(seed)
    L = []; tries = 0
    while len(L) < n and tries < 20000:
        tries += 1
        c = {"x": rng.uniform(x0, x1), "z": rng.uniform(z0, z1) + (rng.uniform(-3.5, -0.4) if rng.random() < 0.3 else 0),
             "v": rng.uniform(0.21, 0.27), "yaw": rng.uniform(0, 6.28), "spin": rng.normal(0, 0.05),
             "motif": SP.MOTIFS[rng.choice(5, p=[0.3, 0.2, 0.2, 0.15, 0.15])], "watts": rng.uniform(1.1, 1.5)}
        if all(min(np.hypot(c["x"] + c["v"] * t - o["x"] - o["v"] * t, c["z"] - o["z"]) for t in (0.0, 5.0, 10.0)) > 0.45 for o in L):
            c["name"] = f"lan{len(L):02d}"; L.append(c)
    return L


def lantern_nodes_tracks(kit, L, ts, t_world=0.0, x_shift=0.0):
    """Nodes and bobbing/drifting tracks for a list of lanterns. t_world offsets the wave clock and the drift."""
    nodes, tracks = [], []
    for l in L:
        nodes.append(SP.lantern_node(kit, l["name"], l.get("motif"), watts=l.get("watts", 2.4)))
        kt, kr = [], []
        prev = None
        for t in ts[::4]:
            tw = t + t_world
            x = l["x"] + x_shift + l["v"] * tw
            pos, (pit, rol) = SP.raft_pose(x, l["z"], tw, load=l.get("load", 0.0))
            q = quat(Ry(l["yaw"] + l["spin"] * tw) @ Rx(pit) @ Rz(rol))
            if prev is not None and np.dot(prev, q) < 0:
                q = -q
            prev = q
            kt.append([round(float(t), 6), r6(pos)]); kr.append([round(float(t), 6), [round(float(v), 7) for v in q]])
        tracks.append(track(["nodes", l["name"], "translation"], kt)); tracks.append(track(["nodes", l["name"], "rotation"], kr))
    return nodes, tracks


def fireflies(kit_mats, n, seed, box_, ts):
    """Small drifting green lights: emissive beads (no lights of their own)."""
    rng = np.random.default_rng(seed)
    nodes, tracks = [], []
    for i in range(n):
        p0 = np.array([rng.uniform(*box_[0]), rng.uniform(*box_[1]), rng.uniform(*box_[2])])
        f = rng.uniform(0.2, 0.6, 3); ph = rng.uniform(0, 6.28, 3); amp = rng.uniform(0.03, 0.10, 3)
        name = f"ffly{i:02d}"
        nodes.append({"type": "mesh", "name": name, "geometry": "ffly", "materials": ["ffly"], "visible_shadow": False,
                      "translation": r6(p0)})
        ks = [[round(float(t), 6), r6(p0 + amp * np.sin(2 * math.pi * f * t + ph))] for t in ts[::8]]
        tracks.append(track(["nodes", name, "translation"], ks))
    return nodes, tracks


# ------------------------------------------------------------------ light rigs
def base_lights(moon=0.5, sky=1.0, moon_col=(0.55, 0.68, 1.0)):
    return [light(name="sky", shape="environment", material="skyenv", energy=sky),
            light(name="moonlight", shape="sun", angle=0.03, energy=moon, color=moon_col,
                  translation=MOON * 100, target=[0, 0, 0])]


KITS = {}


def kits():
    if not KITS:
        s = SP.build(); t = TR.build()
        # extras that belong to no one kit
        from mesh import sphere
        s.geom("ffly", sphere(0.0028, 12, 8))
        s.mats["ffly"] = {"inputs": {"base_color": [0, 0, 0], "specular_weight": 0.0, "emission_luminance": 55.0, "emission_color": [0.8, 1.0, 0.35]}}
        s.geom("moondisc", sphere(1.0, 64, 32))
        s.geom("drop", sphere(1.0, 16, 10))
        from noise import spectral_rect
        from common import save_rgb
        mm = spectral_rect(256, 512, 2.6, 61, fmin=2, fmax=40); mf = spectral_rect(256, 512, 1.6, 62, fmin=20, fmax=120)
        tone = np.clip(0.80 - 0.22 * np.clip(mm, -0.2, 1.6) + 0.04 * mf, 0.35, 1.0)[..., None] * np.array([0.86, 0.92, 1.0])
        save_rgb("moon_e.png", tone)
        s.image("moon_e", "moon_e.png", data=False)
        s.mats["moon"]["inputs"]["emission_color"] = {"image": "moon_e"}
        # a soft halo round the moon: a far card facing the scene, its opacity falling off from the centre
        from mesh import quad
        hh = np.hypot(*np.mgrid[-128:128, -128:128]) / 128.0
        save_gray = __import__("common").save_gray
        save_gray("halo_o.png", np.clip(0.30 * np.exp(-(hh / 0.22) ** 1.3) - 0.004, 0, 1) * (hh < 0.98))
        s.image("halo_o", "halo_o.png", wrap=False)
        s.geom("halo", quad([-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], uv=[[0, 1], [1, 1], [1, 0], [0, 0]]))
        s.mats["halo"] = {"inputs": {"base_color": [0, 0, 0], "specular_weight": 0.0, "emission_luminance": 1.6, "emission_color": [0.62, 0.75, 1.0],
                                     "geometry_opacity": {"image": "halo_o"}}}
        from common import save_hdr
        h, w = 128, 256
        v = (np.arange(h) + 0.5) / h; el = (0.5 - v) * math.pi; tt = np.clip(np.sin(el), -1, 1)[:, None, None]
        zen = np.array([0.012, 0.022, 0.055]); hor = np.array([0.030, 0.048, 0.090]); gnd = np.array([0.004, 0.006, 0.010])
        img = np.where(tt >= 0, hor + (zen - hor) * np.sqrt(np.clip(tt, 0, 1)), hor + (gnd - hor) * np.sqrt(np.clip(-tt, 0, 1)))
        save_hdr("night.hdr", np.broadcast_to(img, (h, w, 3)))
        s.imgs["night"] = {"file": "tex/night.hdr"}
        s.mats["skyenv"] = {"program": "std/environment_image", "inputs": {"image": {"image": "night"}}}
        print(f"set.bin {s.write():.1f} MB, toro.bin {t.write():.1f} MB")
        KITS["set"], KITS["toro"] = s, t
    return KITS["set"], KITS["toro"]


def moon_node():
    d = 420.0
    from common import rot_from_to
    q = quat(rot_from_to([0, 0, 1], -MOON))
    return {"type": "node", "name": "moonrig", "children": [
        {"type": "mesh", "name": "moon", "geometry": "moondisc", "materials": ["moon"], "visible_shadow": False,
         "translation": r6(MOON * d), "scale": [d * 0.02] * 3},
        {"type": "mesh", "name": "halo", "geometry": "halo", "materials": ["halo"], "visible_shadow": False,
         "translation": r6(MOON * (d + 8)), "rotation": [float(v) for v in q], "scale": [d * 0.02 * 8] * 3}]}


# ------------------------------------------------------------------ lights and the wide camera
def rect(name, pos, target, size, energy, color, **kw):
    return light(name=name, shape="rectangle", size=size[0], size_y=size[1], energy=energy, color=color, translation=pos, target=target,
                 visible_camera=False, **kw)


COOL = [0.45, 0.60, 1.0]
CAM_WIDE = dict(pos=(2.0, 0.24, 0.05), target=(-0.94, 0.45, -0.46), lens=30, fstop=5.6, focus=3.0)
