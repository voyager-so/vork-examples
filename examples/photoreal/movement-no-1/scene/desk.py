"""The study: a walnut desk against a plaster wall, and the things on it (metres, desk top at y = DESK_Y).

Near the movement (in focus): watchmaker's tweezers and a loupe. Behind it (soft): an echeveria in a terracotta pot,
a stoneware mug on a cloth notebook with a fountain pen. Everything is procedural."""
import math
import numpy as np
from mesh import Mesh, T, S, Rx, Ry, Rz, merge, recompute_normals, grid_surface, revolve, rounded_box, tube, chain
import woodtex

DESK_Y = -0.004
WALL_Z = -0.46
DESK = (-0.80, 0.80, WALL_Z, 0.42)          # x0 x1 z0 z1
PLANT = (0.03, -0.29)                       # (x, z) of the pot
MUG = (0.205, -0.235)
BOOK = (0.30, -0.14, math.radians(-24))
TWEEZERS = (-0.068, -0.028, math.radians(75))
DRIVER = (0.070, 0.016, math.radians(58))
FOOTPRINT = (-0.031, 0.034, -0.037, 0.033)   # the movement's bedplate (x0 x1 z0 z1)

MATERIALS = {
    'walnut': {"inputs": {"base_color": {"image": "walnut_col"}, "specular_roughness": 0.45,
                          "geometry_normal": {"image": "walnut_nrm"}, "coat_weight": 0.7,
                          "coat_roughness": {"image": "walnut_crough"}, "coat_ior": 1.5}},
    'plaster': {"inputs": {"base_color": [0.50, 0.475, 0.44], "specular_roughness": 0.85, "specular_weight": 0.3}},
    'terracotta': {"inputs": {"base_color": [0.50, 0.22, 0.12], "specular_roughness": 0.8, "specular_weight": 0.4}},
    'soil': {"inputs": {"base_color": [0.035, 0.027, 0.02], "specular_roughness": 0.95}},
    'grit': {"inputs": {"base_color": [0.55, 0.53, 0.50], "specular_roughness": 0.7}},
    'leaf': {"inputs": {"base_color": [0.30, 0.42, 0.36], "specular_roughness": 0.5, "fuzz_weight": 0.45,
                        "fuzz_color": [0.78, 0.84, 0.86], "fuzz_roughness": 0.6, "subsurface_weight": 0.0}},
    'glaze': {"inputs": {"base_color": [0.07, 0.11, 0.17], "specular_roughness": 0.09, "specular_ior": 1.5}},
    'clay_foot': {"inputs": {"base_color": [0.42, 0.36, 0.30], "specular_roughness": 0.9}},
    'coffee': {"inputs": {"base_color": [0.025, 0.012, 0.006], "specular_roughness": 0.04}},
    'cloth': {"inputs": {"base_color": [0.045, 0.075, 0.055], "specular_roughness": 0.75, "fuzz_weight": 0.6,
                         "fuzz_color": [0.35, 0.42, 0.37], "fuzz_roughness": 0.7}},
    'paper': {"inputs": {"base_color": [0.74, 0.69, 0.58], "specular_roughness": 0.9}},
    'elastic': {"inputs": {"base_color": [0.02, 0.02, 0.02], "specular_roughness": 0.6}},
    'resin': {"inputs": {"base_color": [0.012, 0.012, 0.014], "specular_roughness": 0.08, "coat_weight": 1.0,
                         "coat_roughness": 0.03}},
    'gilt': {"inputs": {"base_color": [0.93, 0.74, 0.43], "base_metalness": 1.0, "specular_roughness": 0.2}},
    'tool_steel': {"inputs": {"base_color": [0.72, 0.73, 0.75], "base_metalness": 1.0, "specular_roughness": 0.22,
                              "specular_roughness_anisotropy": 0.6}},
    'polished': {"inputs": {"base_color": [0.80, 0.81, 0.83], "base_metalness": 1.0, "specular_roughness": 0.06}},
    'blued_tool': {"inputs": {"base_color": [0.05, 0.10, 0.42], "base_metalness": 1.0, "specular_roughness": 0.14}},
    'loupe_body': {"inputs": {"base_color": [0.02, 0.02, 0.022], "specular_roughness": 0.35}},
    'lens_glass': {"inputs": {"base_color": [1, 1, 1], "transmission_weight": 1.0, "specular_ior": 1.52,
                              "specular_roughness": 0.0}},
}
IMAGES = {
    "walnut_col": {"file": "tex/walnut_col.png"},
    "walnut_nrm": {"file": "tex/walnut_nrm.png", "color_space": "Non-Color"},
    "walnut_crough": {"file": "tex/walnut_crough.png", "color_space": "Non-Color"},
}


def place(m, x, z, yaw=0.0, y=DESK_Y):
    return m.xf(chain(T(x, y, z), Ry(yaw)))


def desk_top():
    x0, x1, z0, z1 = DESK
    th = 0.03
    m = rounded_box((x1 - x0, th, z1 - z0), 0.003, seg=4)
    m = m.xf(T((x0 + x1) / 2, DESK_Y - th / 2, (z0 + z1) / 2))
    # top-face UVs: one tile per woodtex.TILE metres, grain along X; plank joints clear of the movement's centre
    m.uv = np.c_[m.p[:, 0] / woodtex.TILE + 0.37, (m.p[:, 2] + 0.05) / woodtex.TILE].astype(np.float32)
    return m


def wall():
    from mesh import quad
    return quad((-1.6, DESK_Y - 0.03, WALL_Z), (1.6, DESK_Y - 0.03, WALL_Z), (1.6, 1.4, WALL_Z), (-1.6, 1.4, WALL_Z))


def pot_and_plant():
    out = {}
    # terracotta pot: tapered, rolled rim, drainage foot (r, y) from the bottom centre up and back down inside
    prof = [(0.0, 0.0), (0.033, 0.0), (0.035, 0.002), (0.041, 0.060), (0.0415, 0.061), (0.046, 0.062),
            (0.0465, 0.074), (0.046, 0.076), (0.0435, 0.0765), (0.0425, 0.074), (0.040, 0.066), (0.0, 0.066)]
    out['terracotta'] = [revolve(prof, segs=96, sub=4)]
    soil = revolve([(0.0, 0.066), (0.040, 0.066), (0.0402, 0.0661), (0.0, 0.0675)], segs=64)
    out['soil'] = [soil]
    # top dressing: small grit stones on the soil
    rng = np.random.default_rng(21)
    from mesh import sphere
    stones = []
    for _ in range(90):
        r = math.sqrt(rng.uniform(0, 1)) * 0.037; a = rng.uniform(0, 2 * math.pi)
        s = rng.uniform(0.0018, 0.0035)
        st = sphere(1.0, 10, 6, scale=(s, s * rng.uniform(0.55, 0.8), s * rng.uniform(0.7, 1.0)))
        stones.append(st.xf(chain(T(r * math.cos(a), 0.067, r * math.sin(a)), Ry(rng.uniform(0, 6.3)))))
    out['grit'] = [merge(stones)]
    # echeveria rosette: thick spoon leaves on the golden angle, opening outward with age
    leaves = []
    N = 46
    for i in range(N):
        f = i / (N - 1)                          # 0 = outer (old), 1 = inner (young)
        L = 0.050 * (1 - 0.62 * f) + rng.normal(0, 0.002)
        W = 0.022 * (1 - 0.5 * f)
        TH = 0.006 * (1 - 0.3 * f)
        tilt = math.radians(12 + 70 * f ** 1.3) + rng.normal(0, 0.05)       # elevation of the leaf from horizontal
        az = i * math.radians(137.508)
        leaves.append(leaf(L, W, TH, tilt).xf(chain(T(0, 0.071 + 0.010 * f, 0), Ry(az))))
    out['leaf'] = [merge(leaves)]
    return out


def leaf(L, W, TH, tilt, ns=24, nt=20):
    def fn(U, V):
        s = V; th = U * 2 * math.pi
        w = W * np.sin(np.pi * np.clip(0.18 + 0.82 * s, 0, 1)) ** 0.7 * (1 - 0.15 * s)
        w = np.where(s > 0.86, w * np.clip((1 - s) / 0.14, 0, 1) ** 0.6, w)
        t = TH * (1 - 0.65 * s) * 0.5
        c, sn = np.cos(th), np.sin(th)
        x = w * c
        y = t * sn + 0.25 * W * (c ** 2) * (0.3 + s)          # cupped upward toward the edges
        # tip: a small upturned point
        y = y + np.where(s > 0.9, (s - 0.9) * 0.08 * L, 0)
        along = s * L
        # lift the leaf about its base by `tilt`, with a gentle upward curl
        ang = tilt + 0.35 * s
        X = x
        Y = along * np.sin(ang) + y * np.cos(ang)
        Z = along * np.cos(ang) - y * np.sin(ang)
        return np.stack([X, Y, Z], -1)
    return grid_surface(fn, nt, ns, wrap_u=True)


def mug():
    out = {}
    # stoneware mug: glazed outside and inside, an unglazed foot ring (r, y)
    outer = [(0.0, 0.0015), (0.030, 0.0015), (0.032, 0.0), (0.0355, 0.0), (0.037, 0.003), (0.0395, 0.012),
             (0.0405, 0.05), (0.0405, 0.090), (0.0398, 0.094), (0.0375, 0.0945), (0.0368, 0.090), (0.0368, 0.012),
             (0.035, 0.008), (0.0, 0.007)]
    body = revolve(outer, segs=128, sub=3)
    out['glaze'] = [body]
    foot = revolve([(0.030, 0.00151), (0.0322, 0.0001), (0.0356, 0.0001), (0.0362, 0.0012)], segs=128)
    out['clay_foot'] = [foot]
    out['coffee'] = [revolve([(0.0, 0.066), (0.0368, 0.066)], segs=96)]
    # handle: a D-shaped loop on +X
    a = np.linspace(-1, 1, 40)
    path = np.c_[0.039 + 0.026 * np.cos(a * 1.45) ** 0.8, 0.052 + 0.024 * np.sin(a * 1.45), np.zeros_like(a)]
    out['glaze'].append(tube(path, 0.0055, segs=20, radii=0.0055 * (1 - 0.2 * np.cos(a * math.pi / 2) ** 2)).xf(S(1, 1, 0.75)))
    return out


def saucer():
    prof = [(0.0, 0.0008), (0.032, 0.0008), (0.034, 0.0), (0.040, 0.0), (0.041, 0.002), (0.058, 0.010),
            (0.0605, 0.0128), (0.0595, 0.0134), (0.056, 0.0118), (0.040, 0.0068), (0.0, 0.0062)]
    return {'glaze': [revolve(prof, segs=128, sub=3)]}


def notebook():
    out = {}
    w, d, h = 0.148, 0.210, 0.016
    cover = 0.0015
    out['cloth'] = [rounded_box((w + 0.004, cover, d + 0.002), 0.0006, 2).xf(T(0.002, h - cover / 2, 0)),
                    rounded_box((w + 0.004, cover, d + 0.002), 0.0006, 2).xf(T(0.002, cover / 2, 0)),
                    rounded_box((0.004, h, d + 0.002), 0.0018, 3).xf(T(-w / 2 - 0.0, h / 2, 0))]
    out['paper'] = [rounded_box((w - 0.002, h - 2 * cover, d - 0.004), 0.0005, 2).xf(T(0.0, h / 2, 0))]
    out['elastic'] = [rounded_box((0.0035, h + 0.0012, d + 0.0034), 0.0004, 2).xf(T(w / 2 - 0.022, h / 2, 0))]
    return out, h


def pen():
    out = {}
    prof = [(0.0, 0.0), (0.0035, 0.002), (0.0062, 0.012), (0.0066, 0.060), (0.0066, 0.062), (0.0068, 0.0625),
            (0.0068, 0.066), (0.0066, 0.0665), (0.0066, 0.128), (0.0058, 0.138), (0.0040, 0.142), (0.0, 0.143)]
    body = revolve(prof, segs=48, sub=2)
    out['resin'] = [body]
    ring = revolve([(0.0066, 0.0618), (0.00695, 0.0622), (0.00695, 0.0663), (0.0066, 0.0667)], segs=48)
    clip_path = np.c_[np.full(20, 0.0075), np.linspace(0.085, 0.130, 20), np.zeros(20)]
    clip = tube(clip_path, 0.0011, segs=12).xf(S(1, 1, 1.8))
    out['gilt'] = [ring, clip]
    # lying along its length (+Y -> +X), resting on its barrel
    return {k: [m.xf(chain(T(0, 0.0068, 0), Rz(-math.pi / 2), T(0, -0.07, 0))) for m in v] for k, v in out.items()}


def tweezers():
    """Watchmaker's tweezers: two tapered blades joined at the back, tips nearly closed; lying flat."""
    L = 0.12
    blades = []
    for side in (-1, 1):
        s = np.linspace(0, 1, 60)
        x = s * L
        gap = 0.0055 * np.sin(np.pi * np.clip(s, 0, 1) ** 0.85) * (1 - s) ** 0.3 + 0.00025
        z = side * (gap + 0.0)
        wid = 0.0045 * (1 - 0.82 * s ** 1.5) + 0.0003
        th = 0.0013 * (1 - 0.4 * s)
        P = []
        for xi, zi, wi, ti in zip(x, z, wid, th):
            P.append((xi, zi, wi, ti))
        blades.append(_strip(P, side))
    m = merge(blades)
    return {'tool_steel': [m.xf(T(-L / 2, 0, 0))]}


def _strip(P, side):
    """A flat blade of width w (in Z, outward from the centre line) and thickness t, along X; a closed box strip."""
    rows = []
    for x, z, w, t in P:
        z0 = z if side > 0 else z - w
        z1 = z + w if side > 0 else z
        rows.append([(x, 0, z0), (x, 0, z1), (x, t, z1), (x, t, z0)])  # UVs run along X (brushing)
    R = np.array(rows)                      # (n, 4, 3)
    n = len(R)
    pos = []; idx = []
    for f in range(4):
        a = R[:, f]; b = R[:, (f + 1) % 4]
        base = len(pos)
        for i in range(n):
            pos += [a[i], b[i]]
        for i in range(n - 1):
            p0 = base + 2 * i
            idx += [p0, p0 + 2, p0 + 3, p0, p0 + 3, p0 + 1]
    for end in (0, n - 1):
        base = len(pos); pos += list(R[end])
        q = [base, base + 1, base + 2, base, base + 2, base + 3]
        idx += q if end == n - 1 else q[::-1]
    pos_a = np.array(pos)
    m = Mesh(pos_a, None, np.c_[pos_a[:, 0], pos_a[:, 2]] * 20.0, idx)
    m = recompute_normals(m)
    c = np.array(pos).mean(0)
    f = m.idx.reshape(-1, 3); p = m.p
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    if (fn * (p[f[:, 0]] - c)).sum() < 0:
        m.idx = f[:, ::-1].reshape(-1).copy(); m = recompute_normals(m)
    return m


def loupe():
    """A watchmaker's eye loupe lying on its side: black flared body, a glass lens in the small end."""
    body = revolve([(0.0125, 0.0), (0.0165, 0.0), (0.0175, 0.002), (0.0140, 0.020), (0.0110, 0.029),
                    (0.0112, 0.031), (0.0090, 0.031), (0.0088, 0.029), (0.0120, 0.019), (0.0150, 0.002),
                    (0.0145, 0.0004), (0.0125, 0.0)], segs=96, sub=2)
    # plano-convex lens (closed) seated in the small end
    a = np.linspace(0, 1, 16)
    top = [(0.0090 * (1 - x), 0.0298 + 0.0035 * (1 - (1 - x) ** 2) * 0 + 0.0028 * (1 - x ** 2)) for x in a]
    lens = revolve([(0.0, 0.0262)] + [(0.0090, 0.0262), (0.0090, 0.0298)] + top[1:], segs=64)
    # lie it on its side: axis +Y -> along X, rotated so the body's lowest generatrix rests flat on the desk
    tilt = math.atan2(0.0175 - 0.0112, 0.031)
    M = chain(Rz(-math.pi / 2 - tilt), T(0, -0.015, 0))
    lift = -body.xf(M).p[:, 1].min()
    M = chain(T(0, lift, 0), M)
    return {'loupe_body': [body.xf(M)], 'lens_glass': [lens.xf(M)]}


def screwdriver():
    """Watchmaker's screwdriver lying on the desk: fluted nickel handle, polished swivel cap, blued blade (along X)."""
    out = {}
    L0 = -0.045                                    # cap end
    hr = 0.003
    def handle(U, V):
        th = U * 2 * math.pi; s = V
        x = L0 + 0.008 + s * 0.050
        r = hr + 0.00012 * np.abs(np.sin(14 * th)) ** 0.6
        r = r * np.where(s < 0.04, 0.9 + 2.5 * s, 1.0) * np.where(s > 0.96, 1.0 - 2.5 * (s - 0.96), 1.0)
        return np.stack([x, r * np.cos(th), r * np.sin(th)], -1)
    h = grid_surface(handle, 168, 40, wrap_u=True)
    cap = revolve([(0.0, 0.0), (0.0026, 0.0), (0.0032, 0.0006), (0.0033, 0.0072), (0.0031, 0.0080), (0.0, 0.0081)],
                  segs=64, sub=2)
    cap = cap.xf(chain(T(L0, 0, 0), Rz(-math.pi / 2)))
    ferrule = revolve([(0.0, 0.0), (0.0029, 0.0), (0.0029, 0.002), (0.0011, 0.011), (0.0008, 0.0115), (0.0, 0.0115)],
                      segs=48, sub=2).xf(chain(T(L0 + 0.058, 0, 0), Rz(-math.pi / 2)))
    blade = revolve([(0.0, 0.0), (0.0008, 0.0), (0.0008, 0.022), (0.0004, 0.0255), (0.0, 0.0256)], segs=24)
    blade = blade.xf(chain(T(L0 + 0.069, 0, 0), Rz(-math.pi / 2), S(1.0, 1.0, 0.45)))
    out['tool_steel'] = [h, ferrule]
    out['polished'] = [cap]
    out['blued_tool'] = [blade]
    # resting on the handle's flutes: lift by the handle radius
    return {k: [m.xf(T(0, hr + 0.00012, 0)) for m in v] for k, v in out.items()}


def build():
    """{(object name, material): [meshes]} in world metres."""
    objs = {}

    def add(name, d, M):
        for mat, ms in d.items():
            objs.setdefault((name, mat), []).extend(m.xf(M) for m in ms)
    objs[('desk', 'walnut')] = [desk_top()]
    objs[('wall', 'plaster')] = [wall()]
    add('plant', pot_and_plant(), chain(T(PLANT[0], DESK_Y, PLANT[1]), S(0.75)))
    nb, nb_h = notebook()
    bx, bz, byaw = BOOK
    add('book', nb, chain(T(bx, DESK_Y, bz), Ry(byaw)))
    add('pen', pen(), chain(T(bx - 0.005, DESK_Y + nb_h, bz + 0.035), Ry(byaw + math.radians(32))))
    add('mug', mug(), chain(T(MUG[0], DESK_Y + 0.006, MUG[1]), Ry(math.radians(-35)), S(0.72)))
    add('mug', saucer(), T(MUG[0], DESK_Y, MUG[1]))
    add('tweezers', tweezers(), chain(T(TWEEZERS[0], DESK_Y, TWEEZERS[1]), Ry(TWEEZERS[2])))
    add('driver', screwdriver(), chain(T(DRIVER[0], DESK_Y, DRIVER[1]), Ry(DRIVER[2])))
    return objs
