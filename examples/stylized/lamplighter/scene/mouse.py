"""The alley mouse: small, quick and stylized like Pip. A pear-shaped body, a teardrop head with a pointed snout,
big round ears (thin, pink, lit through), bead eyes with a catchlight, whiskers, little pink feet and a segmented
tail. Rigid parts with per-sample transforms, like Pip; the tail is a chain of 16 overlapping capsules.

Mouse-local frame: +z forward, +y up, origin on the ground under the body centre.
"""
import math
import numpy as np
from mesh import Mesh, sphere, revolve, tube, merge, T, S, Rx, Ry, Rz, recompute_normals
from noise import Noise3

N3 = Noise3(23)
NECK = np.array([0.0, 0.026, 0.027])        # head pivot (body frame)
BODY_C = np.array([0.0, 0.0215, 0.0])
TAIL_ROOT = np.array([0.0, 0.016, -0.034])
TAIL_N = 16
TAIL_SEG = 0.0052
FRONT = np.array([0.0095, 0.0, 0.019])
HIND = np.array([0.0125, 0.0, -0.016])

MATS = {
    "mouse_fur": {"inputs": {"base_color": {"attribute": "COLOR_0"}, "specular_roughness": 0.6, "fuzz_weight": 1.0,
                             "fuzz_color": [0.62, 0.55, 0.48], "fuzz_roughness": 0.45, "specular_weight": 0.6}},
    "mouse_ear": {"inputs": {"base_color": [0.62, 0.36, 0.34], "specular_roughness": 0.45, "subsurface_weight": 0.7,
                             "subsurface_color": [0.95, 0.45, 0.4], "subsurface_radius": 0.004, "geometry_thin_walled": True,
                             "fuzz_weight": 0.35, "fuzz_color": [0.8, 0.7, 0.65]}},
    "mouse_pink": {"inputs": {"base_color": [0.6, 0.33, 0.32], "specular_roughness": 0.35, "subsurface_weight": 0.5,
                              "subsurface_color": [0.9, 0.45, 0.4], "subsurface_radius": 0.003}},
    "mouse_nose": {"inputs": {"base_color": [0.6, 0.27, 0.28], "specular_roughness": 0.3, "coat_weight": 0.9,
                              "coat_roughness": 0.06, "subsurface_weight": 0.6, "subsurface_color": [0.95, 0.4, 0.4],
                              "subsurface_radius": 0.002}},
    # fur: curves, coloured root to tip per point
    "mouse_hair": {"inputs": {"base_color": {"attribute": "COLOR_0"}, "specular_roughness": 0.38, "specular_weight": 0.7}},
    "mouse_eye": {"inputs": {"base_color": [0.008, 0.006, 0.006], "specular_roughness": 0.08, "coat_weight": 1.0,
                             "coat_roughness": 0.03}},
    "mouse_whisker": {"inputs": {"base_color": [0.62, 0.6, 0.57], "specular_roughness": 0.25}},
    "mouse_tail": {"inputs": {"base_color": [0.42, 0.3, 0.28], "specular_roughness": 0.45, "subsurface_weight": 0.3,
                              "subsurface_color": [0.8, 0.45, 0.4], "subsurface_radius": 0.002}},
}


def fur_colour(P, N, centre):
    """Warm grey-brown back, cream belly, fine mottling."""
    up = np.clip(N[:, 1], -1, 1)
    back = np.array([0.16, 0.11, 0.075]); belly = np.array([0.42, 0.35, 0.27])   # skin under the fur
    w = np.clip(0.35 - up * 1.1, 0, 1) ** 1.2
    mot = N3.fbm(P * 260.0, 3)
    col = back[None] * (1 - w[:, None]) + belly[None] * w[:, None]
    return (col * (0.88 + 0.18 * mot[:, None])).astype(np.float32)


def outward(m, c):
    """Make the winding and normals face out of the solid (the sphere/revolve helpers wind these inward,
    and fur grows along the normals)."""
    tri = m.idx.reshape(-1, 3); P = m.p.astype(np.float64)
    fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    if np.mean(np.sum(fn * (P[tri[:, 0]] - c), 1)) < 0:
        m.idx = tri[:, ::-1].reshape(-1).copy()
        m = recompute_normals(m)
    return m


def body_mesh():
    m = sphere(1.0, 160, 96)
    p = m.p.astype(np.float64)
    z = p[:, 2]
    # pear: fuller haunches, narrower shoulders, a gentle arch along the back
    x0, y0 = p[:, 0].copy(), p[:, 1].copy()
    k = 1 + 0.16 * (-z) - 0.05 * z * z
    haunch = 0.13 * np.exp(-((z + 0.45) / 0.3) ** 2) * np.clip(np.abs(x0) * 1.4, 0, 1)
    p[:, 0] *= 0.0222 * (k + haunch); p[:, 1] *= 0.0198 * (1 + 0.1 * (-z)); p[:, 2] *= 0.035
    p[:, 1] += 0.0025 * (1 - z * z) * (y0 > 0)
    # neck: the front of the back rises and thickens into the head so there is no ledge at the join
    neck = np.clip((z - 0.35) / 0.65, 0, 1) ** 1.5
    p[:, 1] += 0.0045 * neck * np.clip(y0 + 0.3, 0, 1.3)
    p[:, 2] += 0.002 * neck * np.clip(y0 + 0.2, 0, 1)
    p[:, 1] = np.where(y0 < -0.55, -0.0198 * 0.55 * 1.0 + (p[:, 1] + 0.0198 * 0.55) * 0.6, p[:, 1])   # flatter belly
    p += BODY_C
    m.p = p.astype(np.float32); m = outward(recompute_normals(m), BODY_C)
    m.col = fur_colour(m.p, m.n, BODY_C)
    return m


def head_mesh():
    prof = [(0.0, -0.011), (0.009, -0.0095), (0.0145, -0.005), (0.0162, 0.002), (0.0152, 0.009), (0.0122, 0.0155),
            (0.0085, 0.021), (0.0052, 0.0255), (0.0026, 0.0285), (0.0, 0.0295)]
    m = revolve(prof, segs=160, sub=8).xf(Rx(math.pi / 2))
    p = m.p.astype(np.float64)
    # flatter underneath, a domed brow
    p[:, 1] *= np.where(p[:, 1] < 0, 0.78, 1.0)
    p[:, 1] += 0.0015 * np.exp(-((p[:, 2] - 0.002) / 0.008) ** 2) * (p[:, 1] > 0)
    m.p = p.astype(np.float32); m = outward(recompute_normals(m), np.array([0, 0, 0.009]))
    m.col = fur_colour(m.p, m.n, np.zeros(3))
    return m


def ear_mesh():
    """A round, cupped, thin ear (double-sided through the thin-walled material). Local: disc in xy, cup toward +z."""
    nr, nt = 28, 120
    r = np.linspace(0, 1, nr + 1); th = np.linspace(0, 2 * math.pi, nt, endpoint=False)
    R_, TH = np.meshgrid(r, th, indexing='ij')
    rad = 0.0105 * (1 + 0.06 * np.cos(TH * 2) - 0.08 * np.sin(TH))
    x = R_ * rad * np.cos(TH); y = R_ * rad * np.sin(TH) * 1.05 + 0.0095
    z = 0.0042 * R_ ** 2
    P = np.c_[x.ravel(), y.ravel(), z.ravel()]
    idx = []
    for i in range(nr):
        for j in range(nt):
            a = i * nt + j; b = i * nt + (j + 1) % nt; c = (i + 1) * nt + j; d = (i + 1) * nt + (j + 1) % nt
            idx += [a, c, d, a, d, b]
    m = Mesh(P, np.zeros_like(P), P[:, :2] * 40, idx)
    return recompute_normals(m)


def whiskers():
    ms = []
    rng = np.random.default_rng(5)
    for sg in (1, -1):
        for k in range(4):
            a = 0.25 + 0.22 * k + rng.uniform(-0.05, 0.05)
            L = 0.026 + rng.uniform(-0.004, 0.006)
            pts = []
            for u in np.linspace(0, 1, 10):
                d = np.array([sg * math.cos(a * 0.6) * u * L, (0.25 - 0.35 * k / 3) * u * L * 0.5 - 0.004 * u * u, -math.sin(0.35) * u * L * 0.7])
                pts.append(np.array([sg * 0.0035, -0.0012 + 0.0008 * k / 3, 0.0255]) + d)
            ms.append(tube(np.array(pts), 0.00011, segs=6, caps=False, radii=np.linspace(0.00013, 0.00004, 10)))
    return merge(ms)


def foot_mesh():
    m = merge([sphere(1.0, 16, 10, scale=(0.0038, 0.0022, 0.0058)).xf(T(0, 0.0022, 0.0015))] +
              [sphere(0.0013, 8, 6).xf(T(dx, 0.0013, 0.0068)) for dx in (-0.0022, 0.0, 0.0022)])
    return m


def tail_seg(k):
    r0 = 0.0028 * (1 - k / TAIL_N) ** 0.9 + 0.0007
    r1 = 0.0028 * (1 - (k + 1) / TAIL_N) ** 0.9 + 0.0007
    m = tube(np.array([[0, 0, 0], [0, 0, -TAIL_SEG]]), r0, segs=32, caps=True, radii=np.array([r0, r1]))
    return merge([m, sphere(r1, 32, 16).xf(T(0, 0, -TAIL_SEG))])


def sample_surface(mesh, n, rng):
    """Area-weighted random points on a mesh with interpolated normals."""
    tri = mesh.idx.reshape(-1, 3); P = mesh.p.astype(np.float64); N = mesh.n.astype(np.float64)
    a = P[tri[:, 0]]; b = P[tri[:, 1]]; c = P[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    k = rng.choice(len(tri), n, p=area / area.sum())
    u = rng.uniform(0, 1, n); v = rng.uniform(0, 1, n)
    flip = u + v > 1; u[flip] = 1 - u[flip]; v[flip] = 1 - v[flip]
    w = 1 - u - v
    p = a[k] * w[:, None] + b[k] * u[:, None] + c[k] * v[:, None]
    nn = N[tri[k, 0]] * w[:, None] + N[tri[k, 1]] * u[:, None] + N[tri[k, 2]] * v[:, None]
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    return p, nn


def fur(mesh, n, rng, comb, length, skip=None, belly_y=None, seed=0, guard=0.12, clump_cell=0.0018,
        clump_pull=0.5, lift=(0.28, 0.48)):
    """Groomed fur as curves on a part mesh, in the part's own frame. Two coats: a dense undercoat and sparse
    long guard hairs that stand off the surface and break the silhouette. Hairs gather into clumps (tips pulled
    toward their clump's mean), and the comb direction flows with a smooth noise field so the coat reads groomed.
    comb(p) -> unnormalised comb direction; length(p) -> hair length (m). Returns P, widths, counts, colours."""
    p, nn = sample_surface(mesh, n, rng)
    if skip is not None:
        keep = ~skip(p)
        p, nn = p[keep], nn[keep]
    n = len(p)
    NP = 6
    c = comb(p)
    # direction flow: a slow swirl on top of the comb
    flow = np.stack([N3.fbm(p * 90.0 + o, 3) for o in (0.0, 17.3, 41.9)], 1) - 0.5
    c = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-12) + 0.55 * flow
    c = c - nn * np.sum(c * nn, 1, keepdims=True)
    c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-12
    ang = rng.normal(0, 0.18, n)
    bx = np.cross(nn, c)
    c = c * np.cos(ang)[:, None] + bx * np.sin(ang)[:, None]
    is_guard = rng.uniform(0, 1, n) < guard
    L = length(p) * rng.uniform(0.8, 1.2, n) * np.where(is_guard, rng.uniform(1.5, 1.9, n), 1.0)
    lf = rng.uniform(lift[0], lift[1], n) + is_guard * rng.uniform(0.15, 0.35, n)
    curl = rng.normal(0, 0.05, (n, 3))
    ts = np.linspace(0, 1, NP)
    pts = np.zeros((n, NP, 3))
    for k, t in enumerate(ts):
        pts[:, k] = p - nn * 0.00015 + L[:, None] * (c * 0.92 * t + nn * (lf[:, None] * t - 0.2 * t * t) + curl * t * t)
    # clumps: undercoat hairs in the same small cell lean their tips together
    cell = np.floor(p / clump_cell).astype(np.int64)
    key = (cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) ^ (cell[:, 2] * 83492791)
    _, inv = np.unique(key, return_inverse=True)
    cnt = np.bincount(inv).astype(float)
    tips = pts[:, -1]
    mean_tip = np.stack([np.bincount(inv, weights=tips[:, d]) for d in range(3)], 1) / cnt[:, None]
    pull = clump_pull * rng.uniform(0.6, 1.1, n) * (~is_guard)
    for k, t in enumerate(ts):
        w = (pull * t ** 1.6)[:, None]
        target = pts[:, k] + (mean_tip[inv] - tips) * (t ** 1.2)
        pts[:, k] = pts[:, k] * (1 - w) + target * w
    wr = np.array([0.000115, 0.0001, 0.000085, 0.000065, 0.000042, 0.000018])
    W = (np.tile(wr, (n, 1)) * np.where(is_guard, 0.85, 1.0)[:, None]).astype(np.float32).reshape(-1)
    # agouti: dark root, warm band, light tip; guard hairs end in a dark tip (the pepper); cream on the belly
    up = nn[:, 1] if belly_y is None else (p[:, 1] - belly_y) / 0.02
    belly = np.clip(0.3 - up * 1.4, 0, 1)
    var = rng.uniform(0.85, 1.15, n)[:, None]
    root = np.array([0.09, 0.07, 0.06]); mid = np.array([0.36, 0.24, 0.14]); tip = np.array([0.56, 0.44, 0.31])
    gtip = np.array([0.07, 0.055, 0.045])
    cream = np.array([0.66, 0.58, 0.48])
    cols = []
    for t in ts:
        base = root * (1 - min(t / 0.4, 1)) + mid * min(t / 0.4, 1) if t <= 0.6 else mid * (1 - (t - 0.6) / 0.4) + tip * ((t - 0.6) / 0.4)
        gb = base if t < 0.7 else base * (1 - (t - 0.7) / 0.3) + gtip * ((t - 0.7) / 0.3)
        b2 = np.where(is_guard[:, None], gb[None], base[None])
        cc = b2 * (1 - belly[:, None]) + (cream * (0.75 + 0.25 * t))[None] * belly[:, None]
        cols.append(cc * var)
    C = np.stack(cols, 1)
    return pts.reshape(-1, 3).astype(np.float32), W, np.full(n, NP, np.uint32), C.reshape(-1, 3).astype(np.float32)


def whisker_curves(rng):
    P = []; W = []; C = []; cnt = []
    for sg in (1, -1):
        for k in range(5):
            a = 0.2 + 0.2 * k + rng.uniform(-0.04, 0.04)
            L = 0.03 + rng.uniform(-0.004, 0.008)
            root = np.array([sg * 0.0036, -0.0014 + 0.0011 * k / 4, 0.0252 - 0.0006 * k])
            for i in range(8):
                u = i / 7
                d = np.array([sg * math.cos(a * 0.55) * u * L, (0.18 - 0.36 * k / 4) * u * L * 0.5 - 0.006 * u * u,
                              -math.sin(0.4) * u * L * 0.75])
                P.append(root + d); W.append(0.00017 * (1 - u) + 0.00003); C.append([0.62, 0.6, 0.57])
            cnt.append(8)
    return np.array(P, np.float32), np.array(W, np.float32), np.array(cnt, np.uint32), np.array(C, np.float32)


def fur_parts(rng):
    """Curves for the body and head fur and the whiskers, each in its part's frame."""
    body = body_mesh(); head = head_mesh()
    fb = fur(body, 200000, rng,
             comb=lambda p: np.c_[np.zeros(len(p)), -0.3 * np.ones(len(p)), -np.ones(len(p))],
             length=lambda p: (0.0045 - 0.0014 * np.clip((p[:, 2] - 0.012) / 0.02, 0, 1)) * (0.4 + 0.6 * np.clip((p[:, 1] - 0.006) / 0.012, 0, 1)),
             skip=lambda p: (p[:, 2] < -0.031) & (np.abs(p[:, 0]) < 0.006) & (np.abs(p[:, 1] - TAIL_ROOT[1]) < 0.006),
             belly_y=BODY_C[1])
    eyes = [np.array([sg * 0.0098, 0.0058, 0.0125]) for sg in (1, -1)]
    fh = fur(head, 70000, rng,
             comb=lambda p: np.c_[np.zeros(len(p)), 0.15 * np.ones(len(p)), -np.ones(len(p))],
             length=lambda p: (0.0022 + 0.0026 * np.clip(-p[:, 2] / 0.009, 0, 1) - 0.0016 * np.clip((p[:, 2] - 0.008) / 0.018, 0, 1)) * np.clip(np.minimum(np.linalg.norm(p - eyes[0], axis=1), np.linalg.norm(p - eyes[1], axis=1)) / 0.009, 0.45, 1.0),
             skip=lambda p: (p[:, 2] > 0.0262) | (np.linalg.norm(p - eyes[0], axis=1) < 0.0058) | (np.linalg.norm(p - eyes[1], axis=1) < 0.0058),
             belly_y=0.0)
    return {"furbody": fb, "furhead": fh, "whisk": whisker_curves(rng)}


def parts():
    out = {"body": (body_mesh(), "mouse_fur"), "head": (head_mesh(), "mouse_fur"),
           "nose": (sphere(0.0029, 48, 28).xf(T(0, 0.0, 0.0292)), "mouse_nose"),
           "eyes": (merge([sphere(0.0034, 48, 28).xf(T(sg * 0.0098, 0.0058, 0.0125)) for sg in (1, -1)]), "mouse_eye"),
           "earL": (ear_mesh(), "mouse_ear"), "earR": (ear_mesh().xf(S(-1, 1, 1)), "mouse_ear"),
           "foot": (foot_mesh(), "mouse_pink")}
    for k in range(TAIL_N):
        out[f"tail{k}"] = (tail_seg(k), "mouse_tail")
    return out


def pose_parts(st, ground_fn):
    """st: dict with x, z, yaw, bob, pitch, rear, hy, hp, hr, earflick, whisk, feet (list of 4 local foot offsets
    (x, y, z) relative to the planted stance), tailwave (phase), tailamp, tailup.
    Returns world matrices of each part (feet as foot0..3)."""
    x, z, yaw = st['x'], st['z'], st['yaw']
    g = ground_fn(x, z)
    base = T(x, g, z) @ Ry(yaw)
    # rear up: rotate the body about the hind feet
    hp_ = np.array([0, 0.004, HIND[2]])
    B = base @ T(0, st['bob'], 0) @ T(*hp_) @ Rx(-st['rear'] + st['pitch']) @ T(*(-hp_))
    W = {"body": B}
    H = B @ T(*NECK) @ Ry(st['hy']) @ Rx(st['hp']) @ Rz(st['hr'])
    W["head"] = H; W["nose"] = H @ T(0, 0, 0.0292) @ S(1 + 0.08 * st.get('sniff', 0.0)) @ T(0, 0, -0.0292)
    W["eyes"] = H
    for s, sg in (("L", 1), ("R", -1)):
        W["ear" + s] = H @ T(sg * 0.0075, 0.0105, -0.0035) @ Ry(sg * 0.55) @ Rz(-sg * 0.35) @ Rx(-0.25 - st['earflick'] * (0.4 if s == "L" else 0.25))
    W["whisk"] = H @ T(0, -0.001, 0.025) @ Ry(0) @ Rx(st['whisk']) @ T(0, 0.001, -0.025)
    feet = st['feet']
    for i, (fx, fz) in enumerate(((FRONT[0], FRONT[2]), (-FRONT[0], FRONT[2]), (HIND[0], HIND[2]), (-HIND[0], HIND[2]))):
        o = feet[i]
        lp = np.array([fx + o[0], o[1], fz + o[2]])
        if i < 2 and st['rear'] > 0:
            # front paws lift with the body when rearing, tucked under the chin
            lp = (np.linalg.inv(base) @ B @ np.r_[np.array([fx * 0.6, 0.012, fz + 0.004]), 1])[:3] * min(st['rear'] / 0.3, 1) + lp * (1 - min(st['rear'] / 0.3, 1))
        wp = (base @ np.r_[lp, 1])[:3]
        gy = ground_fn(wp[0], wp[2])
        wp[1] = max(wp[1], gy + o[1]) if (i >= 2 or st['rear'] <= 0) else max(wp[1], gy)
        W[f"foot{i}"] = T(*wp) @ Ry(yaw)
    # tail: from the root, a travelling wave in yaw, resting on/above the ground
    M = B @ T(*TAIL_ROOT) @ Rx(-0.35 + st['tailup'])
    for k in range(TAIL_N):
        u = k / TAIL_N
        a = st['tailamp'] * math.sin(st['tailwave'] - u * 5.0) * (0.3 + u)
        M = M @ Ry(a / TAIL_N * 6) @ Rx(0.06 - 0.02 * k / TAIL_N)
        W[f"tail{k}"] = M.copy()
        tip = (M @ np.array([0, 0, -TAIL_SEG, 1]))[:3]
        gy = ground_fn(tip[0], tip[2]) + 0.0012
        if tip[1] < gy:
            # bend up so the next segments drape along the cobbles instead of sinking
            lift = (gy - tip[1]) / TAIL_SEG
            M = M @ Rx(-min(lift, 0.5))
            W[f"tail{k}"] = M.copy()
        M = M @ T(0, 0, -TAIL_SEG)
    return W


class Scurry:
    """Ground path with times: list of (t, (x, z)). Between knots: Catmull-Rom. hold windows are where it stops
    (speed 0). The gait: a 9 Hz bound whose stride matches the speed so the feet do not slide."""

    def __init__(self, way, acts):
        self.way = [(float(t), np.asarray(p, float)) for t, p in way]
        self.acts = acts      # callable(t) -> dict of overrides (rear, hy, hp, whisk, earflick, sniff, crouch)

    def p(self, t):
        w = self.way
        if t <= w[0][0]:
            return w[0][1]
        if t >= w[-1][0]:
            return w[-1][1]
        for i in range(len(w) - 1):
            if w[i][0] <= t <= w[i + 1][0]:
                p0 = w[max(i - 1, 0)][1]; p1 = w[i][1]; p2 = w[i + 1][1]; p3 = w[min(i + 2, len(w) - 1)][1]
                if np.allclose(p1, p2):
                    return p1
                u = (t - w[i][0]) / (w[i + 1][0] - w[i][0])
                u = u * u * (3 - 2 * u) if (np.allclose(p0, p1) or np.allclose(p2, p3)) else u
                u2, u3 = u * u, u * u * u
                return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u3)

    def state(self, t):
        dt = 1 / 240
        p = self.p(t)
        v = (self.p(t + dt) - self.p(t - dt)) / (2 * dt)
        sp = float(np.linalg.norm(v))
        # heading: from velocity when moving, held when stopped
        if sp > 0.02:
            yaw = math.atan2(v[0], v[1])
        else:
            yaw = self._last_yaw(t)
        f = 9.0
        ph = 2 * math.pi * f * t
        A = min(sp / (2 * math.pi * f), 0.012)
        run = min(sp / 0.25, 1.0)
        feet = []
        for i, off in enumerate((0.0, 0.35, math.pi, math.pi + 0.35)):
            c = math.cos(ph + off); s = math.sin(ph + off)
            feet.append(np.array([0.0, 0.0035 * max(0.0, s) * run, A * c]))
        st = {"x": p[0], "z": p[1], "yaw": yaw, "bob": 0.0035 * abs(math.sin(ph)) * run, "pitch": 0.07 * math.sin(ph + 0.6) * run,
              "rear": 0.0, "hy": 0.0, "hp": -0.05 * run, "hr": 0.0, "earflick": 0.0, "whisk": 0.0, "feet": feet,
              "tailwave": t * (14.0 if run > 0.2 else 3.5), "tailamp": 0.35 + 0.25 * run, "tailup": 0.1 * run, "sniff": 0.0}
        st.update(self.acts(t, st))
        return st

    def _last_yaw(self, t):
        dt = 1 / 120
        tt = t
        for _ in range(400):
            tt -= dt
            a = self.p(tt - dt); b = self.p(tt + dt)
            v = (b - a)
            if np.linalg.norm(v) / (2 * dt) > 0.02:
                return math.atan2(v[0], v[1])
        tt = t
        for _ in range(400):
            tt += dt
            a = self.p(tt - dt); b = self.p(tt + dt)
            v = (b - a)
            if np.linalg.norm(v) / (2 * dt) > 0.02:
                return math.atan2(v[0], v[1])
        return 0.0
