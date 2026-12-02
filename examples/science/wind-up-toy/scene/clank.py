"""Clank: a boxy lithographed-tin wind-up robot, 18 cm tall, waving from a sunny tabletop.

Shape language: rectangles with soft corners, big round eyes, a butterfly key on the back. Materials: tomato-red
and cream printed tin with worn edges showing bright tin, chrome bezels, glass eye domes, a red glass head lamp.
"""
import math
import numpy as np
from mesh import Mesh, merge, T, S, Rx, Ry, Rz, chain, rounded_box, sphere, tube, torus, revolve, superellipsoid, box, recompute_normals
from common import Scene, save_rgb, save_gray, save_normal, plain, room_env, hemisphere_cap, disc, orient_out
import textures as TX
from noise import spectral, Noise3

RED = (0.62, 0.06, 0.035)
CREAM = (0.78, 0.68, 0.48)


def chest_print(w=1024, h=896):
    """Lithographed chest plate: cream field, red border, a gauge, three printed buttons, a grille, slight misregister."""
    y, x = np.mgrid[0:h, 0:w]
    u = (x + 0.5) / w; v = (y + 0.5) / h
    col = np.ones((h, w, 3)) * np.array([0.8, 0.7, 0.48])
    ink = lambda mask, c, o=1.0: col.__setitem__(slice(None), col * (1 - o * mask[..., None]) + np.asarray(c) * o * mask[..., None])
    px = 1.5 / w
    # border band and inner pinstripe
    bd = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v) * h / w)
    ink(TX.aa(bd - 0.055, px), (0.5, 0.04, 0.03))
    ink(TX.aa(np.abs(bd - 0.075) - 0.004, px), (0.06, 0.05, 0.05))
    # gauge (upper half): dark ring, cream face, ticks, red needle
    cx, cy, r = 0.5, 0.36, 0.2
    du = (u - cx); dv = (v - cy) * h / w
    d = np.sqrt(du ** 2 + dv ** 2)
    ink(TX.aa(np.abs(d - r) - 0.018, px), (0.08, 0.07, 0.07))
    ink(TX.aa(d - (r - 0.018), px), (0.92, 0.88, 0.72))
    ang = np.arctan2(-dv, du)
    for k in range(11):
        a = math.pi * (0.9 - 0.8 * k / 10)
        along = du * math.cos(a) - dv * math.sin(a)
        perp = du * math.sin(a) + dv * math.cos(a)
        tl = 0.05 if k % 5 == 0 else 0.03
        m = TX.aa(np.abs(perp) - 0.004, px) * TX.aa(np.abs(along - (r - 0.035 - tl / 2)) - tl / 2, px)
        ink(m, (0.08, 0.07, 0.07))
    # coloured arc segments (green-yellow-red)
    for a0, a1, c in ((0.9, 0.55, (0.1, 0.35, 0.12)), (0.55, 0.3, (0.8, 0.6, 0.05)), (0.3, 0.1, (0.6, 0.05, 0.03))):
        ain = (ang >= math.pi * a1) & (ang <= math.pi * a0) & (dv < 0.0 + 1)
        ink(TX.aa(np.abs(d - (r - 0.1)) - 0.012, px) * ain, c)
    a = math.pi * 0.62
    along = du * math.cos(a) - dv * math.sin(a); perp = du * math.sin(a) + dv * math.cos(a)
    ink(TX.aa(np.abs(perp) - 0.006 * (1 - np.clip(along / r, 0, 1)), px) * TX.aa(np.abs(along - r * 0.38) - r * 0.42, px), (0.62, 0.04, 0.03))
    ink(TX.aa(d - 0.025, px), (0.1, 0.08, 0.08))
    # printed buttons with printed highlights (tin toys print their shine)
    for bx, c in ((0.28, (0.08, 0.2, 0.55)), (0.5, (0.85, 0.62, 0.06)), (0.72, (0.12, 0.42, 0.18))):
        bu = u - bx; bv = (v - 0.72) * h / w
        bdist = np.sqrt(bu ** 2 + bv ** 2)
        ink(TX.aa(bdist - 0.075, px), (0.07, 0.06, 0.06))
        ink(TX.aa(bdist - 0.062, px), c)
        hd = np.sqrt((bu + 0.022) ** 2 + (bv + 0.022) ** 2)
        ink(TX.aa(hd - 0.016, px), (0.95, 0.93, 0.85), 0.85)
    # grille lines at the bottom
    gm = (v > 0.86) & (v < 0.93) & (u > 0.2) & (u < 0.8)
    ink(gm * (np.sin(u * 2 * math.pi * 22) > 0.2), (0.12, 0.1, 0.1))
    # halftone-ish paper and ink grain, faint misregistered red shadow
    grain = spectral(min(w, h), 1.0, seed=3, fmin=40)
    grain = np.pad(grain, ((0, h - grain.shape[0]), (0, w - grain.shape[1])), mode='wrap')
    col *= (1 + 0.04 * grain[..., None])
    return np.clip(col, 0, 1)


def side_print(w=512, h=640):
    """Side plate: printed louvres and a row of printed rivets on a dark-red field."""
    y, x = np.mgrid[0:h, 0:w]
    u = (x + 0.5) / w; v = (y + 0.5) / h
    px = 1.5 / w
    col = np.ones((h, w, 3)) * np.array([0.36, 0.035, 0.025])
    ink = lambda mask, c: col.__setitem__(slice(None), col * (1 - mask[..., None]) + np.asarray(c) * mask[..., None])
    for k in range(6):
        cy = 0.2 + k * 0.1
        d = np.maximum(np.abs(v - cy) * h / w - 0.018, np.abs(u - 0.5) - 0.3)
        ink(TX.aa(d, px), (0.05, 0.02, 0.02))
        d2 = np.maximum(np.abs(v - cy + 0.012) * h / w - 0.004, np.abs(u - 0.5) - 0.29)
        ink(TX.aa(d2, px), (0.8, 0.62, 0.42))
    for cx in np.linspace(0.15, 0.85, 6):
        for cy in (0.08, 0.92):
            ink(TX.aa(np.sqrt((u - cx) ** 2 + ((v - cy) * h / w) ** 2) - 0.02, px), (0.85, 0.75, 0.55))
    return np.clip(col, 0, 1)


def eye_print(n=512, look=(0.18, 0.12)):
    """Printed tin eye disc: black rim, white, amber iris with spokes, pupil looking up-left, printed catchlight."""
    u, v = TX.disc_coords(n)
    px = 2.5 / n
    col = np.ones((n, n, 3)) * np.array([0.92, 0.9, 0.84])
    r = np.sqrt(u * u + v * v)
    ink = lambda mask, c: col.__setitem__(slice(None), col * (1 - mask[..., None]) + np.asarray(c) * mask[..., None])
    ink(TX.aa(-(r - 0.86), px), (0.05, 0.04, 0.04))
    iu = u - look[0]; iv = v - look[1]
    ir = np.sqrt(iu ** 2 + iv ** 2)
    ang = np.arctan2(iv, iu)
    iris = np.array([0.85, 0.45, 0.05]) * (0.75 + 0.25 * (np.cos(ang * 24) * 0.5 + 0.5))[..., None]
    iris = iris * (1 - 0.5 * np.clip((ir - 0.3) / 0.25, 0, 1))[..., None]
    m = TX.aa(ir - 0.55, px)[..., None]
    col = col * (1 - m) + iris * m
    ink(TX.aa(np.abs(ir - 0.55) - 0.02, px), (0.1, 0.05, 0.02))
    ink(TX.aa(ir - 0.27, px), (0.02, 0.015, 0.015))
    ink(TX.aa(np.sqrt((iu + 0.17) ** 2 + (iv - 0.17) ** 2) - 0.11, px), (0.97, 0.96, 0.92))
    ink(TX.aa(np.sqrt((iu - 0.18) ** 2 + (iv + 0.2) ** 2) - 0.045, px), (0.9, 0.88, 0.85))
    return np.clip(col, 0, 1)


def body_parts():
    """Clank in his local frame: feet on y=0, facing +Z. Returns {name: (mesh, material, wear)}."""
    P = {}
    # feet: chunky rounded boxes, slight toe-out
    feet = []
    for sx in (-1, 1):
        f = rounded_box((0.036, 0.02, 0.054), 0.008, seg=10).xf(T(sx * 0.024, 0.01, 0.006) @ Ry(sx * 0.12))
        feet.append(f)
    P["feet"] = (merge(feet), "red", (0.006, 0.004))
    # legs: short tin tubes with a collar
    legs = []
    for sx in (-1, 1):
        legs.append(tube([[sx * 0.022, 0.016, 0.0], [sx * 0.022, 0.036, 0.0]], 0.0075, segs=32))
        legs.append(torus(0.0082, 0.0018, 32, 8).xf(T(sx * 0.022, 0.022, 0)))
    P["legs"] = (merge(legs), "tin", (0.004, 0.003))
    # torso
    BY0, BH, BW, BD = 0.034, 0.088, 0.088, 0.064
    body = rounded_box((BW, BH, BD), 0.013, seg=22).xf(T(0, BY0 + BH / 2, 0))
    P["body"] = (body, "red", (0.007, 0.004))
    # waist band: a slightly wider cream rounded band at the bottom of the torso
    band = rounded_box((BW + 0.003, 0.011, BD + 0.003), 0.006, seg=10).xf(T(0, BY0 + 0.007, 0))
    P["band"] = (band, "cream", (0.006, 0.004))
    # chest plate (printed), proud of the front face
    plate = rounded_box((0.064, 0.056, 0.003), 0.006, seg=8).xf(T(0, BY0 + 0.05, BD / 2 + 0.0008))
    pp = plate.p
    uv = np.c_[(pp[:, 0] + 0.032) / 0.064, 1 - (pp[:, 1] - (BY0 + 0.05 - 0.028)) / 0.056]
    plate.uv = np.clip(uv, 0, 1).astype(np.float32)
    P["plate"] = (plate, "chestprint", (0.006, 0.0))
    # printed side plates
    for sx in (-1, 1):
        sp = rounded_box((0.0025, 0.06, 0.048), 0.004, seg=6).xf(T(sx * (BW / 2 + 0.0005), BY0 + 0.046, 0))
        sp.uv = np.c_[0.5 - sx * sp.p[:, 2] / 0.048, 1 - (sp.p[:, 1] - (BY0 + 0.016)) / 0.06].astype(np.float32)
        sp.uv = np.clip(sp.uv, 0, 1)
        P["side%d" % sx] = (sp, "sideprint", (0.006, 0.0))
    # rivets on the torso front corners
    riv = []
    for sx in (-1, 1):
        for yy in (BY0 + 0.016, BY0 + 0.08):
            riv.append(sphere(0.0022, 16, 8).xf(T(sx * 0.0365, yy, BD / 2 - 0.0004)))
    P["rivets"] = (merge(riv), "tin", (0.003, 0.0))
    # shoulder discs
    sh = []
    for sx in (-1, 1):
        sh.append(revolve([(0, 0), (0.014, 0), (0.0145, 0.003), (0.012, 0.006), (0, 0.0062)], segs=48).xf(
            T(sx * BW / 2, BY0 + 0.066, 0) @ Rz(-sx * math.pi / 2)))
    P["shoulders"] = (merge(sh), "cream", (0.005, 0.003))
    # neck: bellows of three tori
    neck = [torus(0.013 - 0.001 * k, 0.0032, 48, 12).xf(T(0, BY0 + BH + 0.002 + k * 0.0052, 0)) for k in range(3)]
    P["neck"] = (merge(neck), "tin", (0.003, 0.006))
    return P


def head_parts():
    """Head in its own frame: base of the head at y=0, facing +Z."""
    P = {}
    HW, HH, HD = 0.08, 0.062, 0.06
    head = rounded_box((HW, HH, HD), 0.016, seg=22).xf(T(0, HH / 2, 0))
    P["head"] = (head, "cream", (0.007, 0.004))
    # eyes: chrome bezel, printed disc, glass dome
    bez, discs, domes = [], [], []
    for sx in (-1, 1):
        M = T(sx * 0.019, 0.036, HD / 2 + 0.0005) @ Rx(math.pi / 2)
        bez.append(revolve([(0.0125, -0.001), (0.0155, -0.001), (0.0162, 0.0015), (0.015, 0.0035), (0.0128, 0.0032), (0.0122, 0.001)], segs=64).xf(M))
        d = disc(0.0126, 64, y=0.0005)
        d.uv = np.c_[0.5 + (d.p[:, 0]) / 0.0252, 0.5 + (d.p[:, 2]) / 0.0252].astype(np.float32)
        if sx < 0:
            pass
        discs.append(d.xf(M))
        domes.append(hemisphere_cap(0.0127, 0.0055, 64, 14).xf(M @ T(0, 0.0006, 0)))
    P["bezels"] = (merge(bez), "chrome", None)
    P["eyediscs"] = (merge(discs), "eyeprint", None)
    P["domes"] = (merge(domes), "glass", None)
    # mouth grille: dark inset with chrome bars
    P["mouth"] = (rounded_box((0.032, 0.011, 0.002), 0.004, seg=6).xf(T(0, 0.0135, HD / 2 + 0.0002)), "dark", None)
    bars = [rounded_box((0.0022, 0.0085, 0.0022), 0.0009, seg=3).xf(T(x, 0.0135, HD / 2 + 0.0012)) for x in np.linspace(-0.012, 0.012, 6)]
    P["bars"] = (merge(bars), "chrome", None)
    # ears: cylinders with red discs; antenna on the right ear
    ears = []; ered = []
    for sx in (-1, 1):
        ears.append(revolve([(0, 0), (0.011, 0), (0.011, 0.006), (0.0085, 0.0075), (0, 0.0075)], segs=48).xf(
            T(sx * HW / 2 - sx * 0.0005, 0.032, 0) @ Rz(-sx * math.pi / 2)))
        ered.append(revolve([(0, 0), (0.0075, 0), (0.007, 0.002), (0, 0.0028)], segs=48).xf(
            T(sx * (HW / 2 + 0.0068), 0.032, 0) @ Rz(-sx * math.pi / 2)))
    P["ears"] = (merge(ears), "tin", (0.004, 0.003))
    P["eardots"] = (merge(ered), "red", (0.004, 0.0))
    ant_path = [[HW / 2 + 0.008, 0.034, 0], [HW / 2 + 0.014, 0.05, 0], [HW / 2 + 0.016, 0.075, -0.002], [HW / 2 + 0.012, 0.094, -0.004]]
    from mesh import catmull
    ant = tube(catmull(np.array(ant_path), 6), 0.0011, segs=12)
    P["antenna"] = (ant, "chrome", None)
    P["antball"] = (sphere(0.004, 24, 12).xf(T(HW / 2 + 0.012, 0.097, -0.004)), "redbead", None)
    # head lamp: brass collar, red glass dome, a small warm bulb inside
    P["lampbase"] = (revolve([(0, 0), (0.011, 0), (0.0112, 0.004), (0.0095, 0.006), (0, 0.006)], segs=48).xf(T(0, HH - 0.0005, -0.004)), "brass", None)
    P["lampdome"] = (hemisphere_cap(0.0088, 0.011, 48, 16).xf(T(0, HH + 0.0055, -0.004)), "redglass", None)
    P["bulb"] = (sphere(0.0035, 24, 12).xf(T(0, HH + 0.0095, -0.004)), "bulb", None)
    return P


def frame_y(origin, ydir, zhint=(0, 0, 1)):
    y = np.asarray(ydir, float); y /= np.linalg.norm(y)
    z = np.asarray(zhint, float) - y * np.dot(zhint, y); z /= np.linalg.norm(z); x = np.cross(y, z)
    m = np.eye(4); m[:3, 0] = x; m[:3, 1] = y; m[:3, 2] = z; m[:3, 3] = origin
    return m


def arm(sx, wave):
    """Rigid tin arm from the shoulder (origin): upper tube, elbow ball, forearm, cuff and a C-pincer claw.
    sx=+1 is Clank's left (+X). Returns (red tin parts, bare tin parts, cream claw)."""
    if wave:
        elbow = np.array([sx * 0.034, 0.012, 0.01]); wrist = elbow + np.array([sx * 0.006, 0.04, 0.008])
    else:
        elbow = np.array([sx * 0.014, -0.034, 0.004]); wrist = elbow + np.array([sx * 0.002, -0.022, 0.026])
    upper = tube([[0, 0, 0], elbow], 0.0072, segs=32)
    fore = tube([elbow, wrist], 0.0068, segs=32)
    ball = sphere(0.0088, 32, 16).xf(T(*elbow))
    d = wrist - elbow
    W = frame_y(wrist, d, zhint=(0, 0, 1) if wave else (0, 1, 0))
    cuff = torus(0.0074, 0.0019, 32, 8).xf(W)
    # pincer: two C jaws that together make a ring open at the tip, the classic tin-robot claw
    jaws = []
    for s in (-1, 1):
        t = np.linspace(0.45, 2.75, 28)
        R0 = 0.0078
        c = np.c_[s * R0 * np.sin(t), 0.0085 - R0 * np.cos(t), np.zeros_like(t)]
        jaws.append(tube(c, 0.003, segs=16, radii=0.0033 - 0.0013 * (t - 0.45) / 2.3))
    knuckle = sphere(0.0072, 32, 16, scale=(1.15, 0.8, 0.9)).xf(T(0, 0.003, 0))
    claw = merge(jaws + [knuckle]).xf(W @ Ry(0.25 if wave else math.pi / 2))
    return merge([upper, fore]), merge([ball, cuff]), claw


def key_mesh():
    """Butterfly wind-up key on the back (-Z), brass."""
    shaft = tube([[0, 0, 0], [0, 0, -0.016]], 0.0028, segs=24)
    hub = revolve([(0, 0), (0.005, 0), (0.0055, 0.003), (0.005, 0.006), (0, 0.006)], segs=32).xf(T(0, 0, -0.016) @ Rx(-math.pi / 2))
    lobes = []
    for s in (-1, 1):
        lob = superellipsoid((0.0125, 0.0105, 0.0022), e=0.55, segs=48, rings=24)
        hole = None
        lobes.append(lob.xf(T(s * 0.0135, 0, -0.0215)))
    bridge = rounded_box((0.016, 0.007, 0.0044), 0.0018, seg=4).xf(T(0, 0, -0.0215))
    return merge([shaft, hub, bridge] + lobes)


def materials(sc):
    """Clank's images and materials."""
    # ---- images and materials
    sc.image("chest", save_rgb("clank_chest", chest_print()))
    sc.image("eye", save_rgb("clank_eye", eye_print()))
    sc.image("side", save_rgb("clank_side", side_print()))
    sc.image("red", plain("red", RED)); sc.image("cream", plain("cream", CREAM))
    sc.paint_mat("red", "red", paint_rough=0.28, coat=0.6, wear_amount=2.0, grime_amount=0.7)
    sc.paint_mat("cream", "cream", paint_rough=0.3, coat=0.5, wear_amount=2.0, grime_amount=0.8)
    sc.paint_mat("sideprint", "side", paint_rough=0.3, coat=0.5, wear_amount=1.5, grime_amount=0.0)
    sc.paint_mat("chestprint", "chest", paint_rough=0.3, coat=0.5, wear_amount=1.2, grime_amount=0.0)
    sc.mat("tin", {"base_color": [0.78, 0.77, 0.74], "base_metalness": 1.0, "specular_roughness": 0.22})
    sc.mat("chrome", {"base_color": [0.9, 0.9, 0.92], "base_metalness": 1.0, "specular_roughness": 0.06})
    sc.mat("brass", {"base_color": [0.85, 0.62, 0.3], "base_metalness": 1.0, "specular_roughness": 0.2})
    sc.mat("dark", {"base_color": [0.02, 0.02, 0.022], "specular_roughness": 0.4})
    sc.mat("eyeprint", {"base_color": {"image": "eye"}, "specular_roughness": 0.35})
    sc.mat("glass", {"transmission_weight": 1.0, "specular_roughness": 0.0, "geometry_thin_walled": True})
    sc.mat("redglass", {"transmission_weight": 1.0, "transmission_color": [0.95, 0.12, 0.06], "specular_roughness": 0.02,
                        "geometry_thin_walled": True})
    sc.mat("bulb", {"base_color": [1, 0.8, 0.6], "emission_luminance": 30.0, "emission_color": [1.0, 0.55, 0.3]})
    sc.mat("redbead", {"base_color": [0.6, 0.03, 0.02], "specular_roughness": 0.1, "coat_weight": 1.0, "coat_roughness": 0.02})



def set_and_lights(sc):
    """Tabletop, wallpaper, toy blocks, marble; window key, sky fill, rim, haze."""
    # ---- set: a wooden tabletop, a striped wallpaper wall, two toy blocks and a marble
    wa, wn, wr = TX.wood(1024)
    sc.image("wood_a", save_rgb("wood_a", wa), True); sc.image("wood_n", save_normal("wood_n", wn), True)
    sc.image("wood_r", save_gray("wood_r", wr), True)
    sc.mat("wood", {"base_color": {"image": "wood_a"}, "geometry_normal": {"image": "wood_n"},
                    "specular_roughness": {"image": "wood_r"}, "coat_weight": 0.7, "coat_roughness": 0.12})
    top = box((1.6, 0.03, 1.0)).xf(T(0, -0.015, -0.1))
    top.uv = (np.c_[top.p[:, 0], top.p[:, 2]] * 1.4).astype(np.float32)
    sc.mesh("table", top, "wood")
    wp = TX.wallpaper(1024) * 0.55
    sc.image("wallpaper", save_rgb("wallpaper", wp), True)
    sc.mat("wall", {"base_color": {"image": "wallpaper"}, "specular_roughness": 0.8})
    wall = box((3.0, 2.0, 0.02)).xf(T(0, 0.6, -0.62))
    wall.uv = (np.c_[wall.p[:, 0], -wall.p[:, 1]] * 2.2).astype(np.float32)
    sc.mesh("wall", wall, "wall")
    # toy blocks behind (painted wood), one blue, one yellow, and a glass marble in front
    sc.image("blue", plain("blue", (0.08, 0.18, 0.5))); sc.image("yellow", plain("yellow", (0.8, 0.55, 0.06)))
    sc.paint_mat("bblue", "blue", metal=(0.45, 0.3, 0.18), paint_rough=0.45, coat=0.2, wear_amount=0.9, metal_rough=0.7)
    sc.paint_mat("byellow", "yellow", metal=(0.45, 0.3, 0.18), paint_rough=0.45, coat=0.2, wear_amount=0.9, metal_rough=0.7)
    b1 = rounded_box((0.05, 0.05, 0.05), 0.004, seg=6)
    sc.mesh("block1", b1.xf(T(-0.13, 0.025, -0.16) @ Ry(0.4)), "bblue", wear=(0.004, 0.0))
    sc.mesh("block2", b1.xf(T(-0.115, 0.075, -0.17) @ Ry(0.9)), "byellow", wear=(0.004, 0.0))
    sc.mat("marble", {"transmission_weight": 1.0, "transmission_color": [0.55, 0.8, 0.95], "transmission_depth": 0.02,
                      "specular_roughness": 0.0, "specular_ior": 1.5})
    sc.mesh("marble", sphere(0.011, 64, 32).xf(T(0.085, 0.011, 0.07)), "marble")
    # ---- light: warm low window key from the left, cool sky fill, a rim from behind right
    sc.image("roomenv", room_env("clank_env", top=(0.16, 0.2, 0.28), horizon=(0.2, 0.2, 0.22), ground=(0.08, 0.06, 0.045),
                                 window=(-1.2, 0.3, 0.35, 0.3, (1.6, 1.3, 1.0))))
    sc.env("roomenv", energy=0.22)
    sc.light("key", "rectangle", size=0.35, size_y=0.45, energy=45.0, color=[1.0, 0.86, 0.68],
             translation=[-0.85, 0.55, 0.55], target=[0, 0.09, 0], visible_camera=False)
    sc.light("rim", "rectangle", size=0.3, size_y=0.3, energy=16.0, color=[0.75, 0.85, 1.0],
             translation=[0.5, 0.4, -0.45], target=[0, 0.12, 0], visible_camera=False)
    sc.light("bounce", "rectangle", size=0.5, size_y=0.3, energy=5.0, color=[1.0, 0.8, 0.6],
             translation=[0.5, 0.05, 0.5], target=[0, 0.08, 0], visible_camera=False)
    sc.haze((1.6, 0.9, 1.4), (0, 0.45, -0.05), scattering=0.02, anisotropy=0.6)


def build(name="clank", res=(1920, 1080)):
    sc = Scene(name)
    sc.render["resolution"] = list(res)
    materials(sc)
    # ---- Clank, placed at the origin turned a little toward camera
    ROOT = Ry(-0.42)
    for k, (m, mat, w) in body_parts().items():
        sc.mesh("c_" + k, m.xf(ROOT), mat, wear=w)
    HEAD = ROOT @ T(0, 0.034 + 0.088 + 0.016, 0.002) @ Ry(0.55) @ Rz(-0.14) @ Rx(0.06)
    for k, (m, mat, w) in head_parts().items():
        kw = {}
        if k in ("domes", "lampdome"):
            kw["visible_shadow"] = False if k == "lampdome" else True
        if k == "bulb":
            kw["visible_shadow"] = False
        sc.mesh("h_" + k, m.xf(HEAD), mat, wear=w, **kw)
    arms = []
    for sx, wave in ((1, False), (-1, True)):
        a, cuff, claw = arm(sx, wave)
        SH = ROOT @ T(sx * (0.044 + 0.006), 0.034 + 0.066, 0)
        sc.mesh(f"arm{sx}", a.xf(SH), "red", wear=(0.0035, 0.003))
        sc.mesh(f"cuff{sx}", cuff.xf(SH), "tin")
        sc.mesh(f"claw{sx}", claw.xf(SH), "cream", wear=(0.002, 0.003))
    sc.mesh("windkey", key_mesh().xf(ROOT @ T(0, 0.034 + 0.05, -0.032) @ Rz(0.5) @ S(1.45, 1.45, 1.2)), "brass")
    # tiny warm light in the head lamp (no shadow from its own dome/bulb)
    hl = HEAD @ np.array([0, 0.062 + 0.0095, -0.004, 1.0])
    sc.light("headlamp", "point", radius=0.003, energy=0.04, color=[1.0, 0.35, 0.18], translation=hl[:3])

    set_and_lights(sc)
    sc.camera(pos=[0.2, 0.13, 0.62], target=[0.0, 0.112, 0.0], lens=50, fstop=3.5)
    sc.write()
    return sc


if __name__ == "__main__":
    import sys
    r = (960, 540) if "draft" in sys.argv else (1920, 1080)
    build("clank", r)
