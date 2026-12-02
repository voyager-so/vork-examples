"""Lamplighter: the drizzle. Streak fields, drops that hit Pip and splash, beads of water on his tin and glass,
rings in the puddles, drips from sills and the lamp arm, and little crowns on the cobbles.

Everything is rigid geometry with baked tracks (the same route as Pip): a falling drop is a small elongated sphere
whose motion blur makes the streak; a splash is a flattening bead plus a spray of droplets on ballistic arcs.
"""
import math
import numpy as np
from mesh import Mesh, sphere, torus, merge, T, S, Rx, Ry, Rz
import robot as RB
import setpiece as SP

FALL = 4.6            # drizzle terminal velocity, m/s (small drops fall at 3-5 m/s)
SLANT = 0.07          # a light breeze leans the rain toward -x... radians
G = 9.81

MATS = {
    # streaks: water, but rough and a little milky so the thin lines catch the lamp and the sky
    "rainstreak": {"inputs": {"base_color": [0.9, 0.93, 1.0], "specular_roughness": 0.18, "transmission_weight": 0.7,
                              "specular_ior": 1.33, "transmission_color": [1, 1, 1]}},
    # beads and droplets sitting on or flying off a surface: thin-walled so the tin shows through un-bent and the
    # bead reads as clear water with a bright highlight, not a dark lens (see NOTES: solid beads went black)
    "bead": {"inputs": {"base_color": [1, 1, 1], "specular_roughness": 0.01, "transmission_weight": 1.0, "specular_ior": 1.33,
                        "geometry_thin_walled": True, "transmission_color": [0.97, 0.98, 1.0], "coat_weight": 0.0}},
    "water": {"inputs": {"base_color": [1, 1, 1], "specular_roughness": 0.02, "transmission_weight": 1.0,
                         "specular_ior": 1.33, "transmission_color": [0.98, 0.99, 1.0]}},
}


def fall_dir():
    d = np.array([-math.sin(SLANT), -math.cos(SLANT), 0.0])
    return d / np.linalg.norm(d)


def geometries(blob):
    """Meshes shared by every rain node."""
    geo = {}
    geo["streak"] = blob.mesh("streak", sphere(1.0, 10, 8, scale=(0.00055, 0.028, 0.00055)))   # 5.6 cm, motion blur adds ~10 cm
    geo["drop"] = blob.mesh("drop", sphere(1.0, 16, 10, scale=(1.0, 1.0, 1.0)))
    # resting bead: a flattened half-ellipsoid sitting on +y (contact disc at y=0, sunk a hair)
    b = sphere(1.0, 24, 14, scale=(1.0, 0.55, 1.0))
    b = Mesh(b.p, b.n, b.uv, b.idx)
    keep = b.p[:, 1] >= -0.08
    tri = b.idx.reshape(-1, 3)
    tri = tri[keep[tri].all(1)]
    b.idx = tri.reshape(-1)
    b.p = b.p.copy(); b.p[:, 1] -= 0.0
    geo["bead"] = blob.mesh("bead", b)
    # ripple ring (R=1), height animated by y scale
    geo["ripple"] = blob.mesh("ripple", torus(1.0, 0.025, 64, 8).xf(S(1, 0.6, 1)))
    return geo


# ------------------------------------------------------------------ streak fields
def streak_field(rng, box, density, dur, speed, exclude, cam_path, name):
    """Instance columns for one layer of streaks. box = (x0, x1, y0, y1, z0, z1) of the visible region; the field
    extends upward by speed*dur so it can fall for the whole shot. exclude(t, p) -> True removes a streak whose path
    passes through a sheltered column (Pip) at the time it gets there."""
    x0, x1, y0, y1, z0, z1 = box
    d = fall_dir()
    travel = speed * dur
    ytop = y1 + travel
    vol = (x1 - x0) * (ytop - y0) * (z1 - z0)
    n = int(vol * density)
    P = np.c_[rng.uniform(x0, x1, n), rng.uniform(y0, ytop, n), rng.uniform(z0, z1, n)]
    # back off the slant so the field covers the box over the whole shot
    P[:, 0] -= d[0] * travel * rng.uniform(0, 1, n)
    keep = np.ones(n, bool)
    # not too close to the lens (a drop on the glass would be a blur blob)
    for (tc, cp) in cam_path:
        q = P + d * speed * tc
        keep &= np.linalg.norm(q - np.asarray(cp), axis=1) > 0.22
    if exclude is not None:
        keep &= exclude(P, d, speed, dur)
    P = P[keep]
    n = len(P)
    q = quat_from_dir(d)
    sc = rng.uniform(0.7, 1.25, n)
    cols = {"T": P.tolist(), "R": [list(q)] * n,
            "S": np.c_[sc * rng.uniform(0.8, 1.2, n), sc, sc * rng.uniform(0.8, 1.2, n)].tolist()}
    return cols, d * travel


def quat_from_dir(d):
    """Quaternion rotating +y onto -d (streak long axis along the fall)."""
    a = np.array([0, 1.0, 0]); b = -np.asarray(d, float); b /= np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b))
    if c < -0.9999:
        return [1.0, 0, 0, 0]
    s = math.sqrt((1 + c) * 2)
    return [v[0] / s, v[1] / s, v[2] / s, s / 2]


# ------------------------------------------------------------------ helpers for keyed nodes
def keyed_node(name, geom, mat, keys, dur, hide_before=None, hide_after=None):
    """keys: list of (t, 4x4). Returns (node, tracks). Hidden (zero scale) outside [first, last]."""
    import scene as SC
    ts = [k[0] for k in keys]; ms = [k[1] for k in keys]
    eps = 1e-4
    t0, t1 = ts[0], ts[-1]
    pre = []; post = []
    if t0 > 0:
        m0 = ms[0].copy(); m0[:3, :3] *= 1e-5
        pre = [(0.0, m0), (max(t0 - eps, 0.0), m0)]
    if t1 < dur:
        m1 = ms[-1].copy(); m1[:3, :3] *= 1e-5
        post = [(min(t1 + eps, dur), m1), (dur, m1)]
    allk = pre + list(zip(ts, ms)) + post
    # de-duplicate equal times
    out = []
    for t, m in allk:
        t = round(t, 6)
        if out and t - out[-1][0] < 2e-6:
            continue
        out.append((t, m))
    Tk, Rk, Sk = SC.track_keys([o[0] for o in out], [o[1] for o in out])
    node = {"type": "mesh", "name": name, "geometry": geom, "materials": [mat],
            "translation": Tk[0][1], "rotation": Rk[0][1], "scale": Sk[0][1]}
    tracks = [{"path": ["nodes", name, p], "interpolation": "LINEAR", "keys": k} for p, k in
              (("translation", Tk), ("rotation", Rk), ("scale", Sk))]
    return node, tracks


def frame_from_normal(p, n):
    n = np.asarray(n, float); n = n / np.linalg.norm(n)
    h = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 0, 1.0])
    x = np.cross(n, h); x /= np.linalg.norm(x); z = np.cross(x, n)
    m = np.eye(4); m[:3, 0] = x; m[:3, 1] = n; m[:3, 2] = z; m[:3, 3] = p
    return m


def samp(t0, t1, rate=96.0):
    n = max(int(math.ceil((t1 - t0) * rate)), 1)
    return [t0 + (t1 - t0) * i / n for i in range(n + 1)]


# ------------------------------------------------------------------ one drop: fall, hit, splash
def drop_event(rng, tag, t_hit, hit_fn, dur, n_spray=6, size=1.0, spray_speed=1.0, bead=True, bead_life=None, ground=None):
    """hit_fn(t) -> (world point, world normal, frame matrix or None). The drop falls along the rain direction and
    lands on the point at t_hit; then a splat bead (attached via frame matrix if given) and a spray of droplets.
    Returns (nodes, tracks)."""
    nodes = []; tracks = []
    d = fall_dir()
    ph, nh, fr = hit_fn(t_hit)
    r = 0.0011 * size
    # falling drop: visible for 0.35 s before the hit (enters from above frame), elongated a little
    keys = []
    for t in samp(max(t_hit - 0.35, 0.0), t_hit):
        p = ph - d * FALL * (t_hit - t)
        m = T(*p) @ rot_y_to(-d) @ S(r, r * 1.35, r)
        keys.append((t, m))
    if len(keys) > 1:
        nd, tr = keyed_node(f"{tag}_drop", "drop", "water", keys, dur)
        nodes.append(nd); tracks += tr
    if t_hit >= dur:
        return nodes, tracks
    # splat bead: spreads fast, recoils, settles to a resting bead (stays attached)
    if bead:
        keys = []
        Linv = None
        if fr is not None:
            Linv = np.linalg.inv(fr(t_hit)) @ frame_from_normal(ph, nh)
        life_end = dur if bead_life is None else min(dur, t_hit + bead_life)
        for t in samp(t_hit, life_end, 96.0):
            u = t - t_hit
            R0 = 0.0026 * size
            rad = R0 * (1.5 * (1 - math.exp(-u * 60)) * math.exp(-u * 9) + 0.8 * (1 - math.exp(-u * 25)))
            hgt = rad * (0.25 + 0.5 * min(u / 0.12, 1.0))
            if bead_life is not None:
                fade = min(max((life_end - t) / 0.12, 0.0), 1.0)
                rad *= 0.3 + 0.7 * fade; hgt *= fade
            base = (fr(t) @ Linv) if fr is not None else frame_from_normal(ph, nh)
            # undo any non-uniform scale of the carrier frame for the bead's own shape
            B = orthonormal(base)
            m = B @ T(0, -0.0002, 0) @ S(max(rad, 1e-5), max(hgt, 1e-5), max(rad, 1e-5))
            keys.append((t, m))
        nd, tr = keyed_node(f"{tag}_bead", "bead", "bead", keys, dur)
        nodes.append(nd); tracks += tr
    # crown: a thin rim of water thrown up round the impact for a few frames
    if bead and size > 1.0:
        keys = []
        Linv = np.linalg.inv(fr(t_hit)) @ frame_from_normal(ph, nh) if fr is not None else None
        for t in samp(t_hit + 0.002, min(t_hit + 0.075, dur), 192.0):
            u = (t - t_hit) / 0.075
            R_ = 0.0016 * size + 0.0055 * size * (1 - (1 - u) ** 2)
            hgt = 0.003 * size * math.sin(math.pi * min(u * 1.3, 1.0))
            base = orthonormal(fr(t) @ Linv) if fr is not None else frame_from_normal(ph, nh)
            keys.append((t, base @ S(R_, max(hgt, 1e-5) / 0.015, R_)))
        if len(keys) > 1:
            nd, tr = keyed_node(f"{tag}_crown", "ripple", "bead", keys, dur)
            nodes.append(nd); tracks += tr
    # spray droplets on ballistic arcs
    for k in range(n_spray):
        a = rng.uniform(0, 2 * math.pi)
        tx = np.cross(nh, [0, 1.0, 0]) if abs(nh[1]) < 0.95 else np.array([1.0, 0, 0])
        tx /= np.linalg.norm(tx); tz = np.cross(nh, tx)
        tang = tx * math.cos(a) + tz * math.sin(a)
        v0 = (nh * rng.uniform(0.35, 0.75) + tang * rng.uniform(0.35, 0.95) + -d * 0.1) * spray_speed
        rr = r * rng.uniform(0.4, 0.75)
        life = rng.uniform(0.11, 0.2)
        keys = []
        for t in samp(t_hit + 0.004, min(t_hit + life, dur), 192.0):
            u = t - t_hit
            p = ph + nh * 0.001 + v0 * u + np.array([0, -0.5 * G * u * u, 0])
            if ground is not None and p[1] < ground:
                break
            vel = v0 + np.array([0, -G * u, 0])
            fade = min(max((t_hit + life - t) / 0.03, 0.0), 1.0)
            s_ = rr * (0.25 + 0.75 * fade)
            keys.append((t, T(*p) @ rot_y_to(vel) @ S(s_, s_ * 1.4, s_)))
        if len(keys) > 1:
            nd, tr = keyed_node(f"{tag}_s{k}", "drop", "bead", keys, dur)
            nodes.append(nd); tracks += tr
    return nodes, tracks


def orthonormal(m):
    out = m.copy()
    for i in range(3):
        out[:3, i] = m[:3, i] / np.linalg.norm(m[:3, i])
    return out


def rot_y_to(v):
    v = np.asarray(v, float); n = np.linalg.norm(v)
    if n < 1e-9:
        return np.eye(4)
    b = v / n; a = np.array([0, 1.0, 0])
    c = float(np.dot(a, b)); ax = np.cross(a, b); s = np.linalg.norm(ax)
    m = np.eye(4)
    if s < 1e-9:
        if c < 0:
            m[:3, :3] = np.diag([1, -1, -1])
        return m
    ax /= s; ang = math.atan2(s, c)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    m[:3, :3] = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
    return m


# ------------------------------------------------------------------ hits on Pip
def pip_hit_points(rng, n):
    """Random hit points on Pip's upper shell (body-local, unsquashed) away from the eye, lid sweep and chimney,
    plus some on the glass dome (eye-local). Returns list of (carrier, local point, local normal)."""
    out = []
    ez = RB.EYE_DIR
    while len(out) < n:
        if rng.uniform() < 0.3:
            # on the dome: spherical cap centre (0,0,-h0+0.006) radius 0.08 in the eye frame
            capr = 0.08; h0 = math.sqrt(capr ** 2 - RB.DOME_R ** 2)
            rr = RB.DOME_R * 0.85 * math.sqrt(rng.uniform()); a = rng.uniform(0, 2 * math.pi)
            x, y = rr * math.cos(a), rr * math.sin(a)
            if y < -0.01:
                continue          # rain comes from above: the upper part of the glass
            c = np.array([0, 0, -h0 + 0.006])
            q = np.array([x, y, 0.0]); q[2] = c[2] + math.sqrt(capr ** 2 - x * x - y * y)
            nn = (q - c) / capr
            out.append(("eye", q, nn))
            continue
        v = rng.normal(0, 1, 3); v /= np.linalg.norm(v)
        if v[1] < 0.35:
            continue
        if np.dot(v, ez) > math.cos(math.radians(62)):
            continue
        if v[1] > 0.93:
            continue      # chimney
        p = v * RB.R; p[1] *= RB.EGG
        nn = np.array([v[0], v[1] / RB.EGG, v[2]]); nn /= np.linalg.norm(nn)
        out.append(("body", p, nn))
    return out


def beads_mesh(rng, carrier, n, rmin=0.0009, rmax=0.0024):
    """Resting beads of rain on Pip: body shell (body-local) or dome (eye-local)."""
    ms = []
    pts = pip_hit_points(rng, n * 4)
    k = 0
    for c, p, nn in pts:
        if c != carrier:
            continue
        r = rng.uniform(rmin, rmax) if c == "body" else rng.uniform(rmin * 0.8, rmax * 0.6)
        if c == "body" and nn[1] < 0.5 and rng.uniform() < 0.5:
            # beads on the steeper flanks are stretched by running down
            sc = (r * 0.8, r * 0.5, r * 1.5)
        else:
            sc = (r, r * 0.7, r)
        b = sphere(1.0, 14, 8, scale=(1.0, 1.0, 1.0))
        tri = b.idx.reshape(-1, 3); keep = b.p[:, 1] >= -0.05
        b.idx = tri[keep[tri].all(1)].reshape(-1)
        F = frame_from_normal(p, nn)
        if c == "body" and sc[2] > sc[0]:
            # long axis down the slope: rotate so local z points downhill
            down = np.array([0, -1.0, 0]) - nn * (-nn[1]); down /= np.linalg.norm(down) + 1e-9
            x = np.cross(nn, down); F[:3, 0] = x; F[:3, 2] = down
        ms.append(b.xf(F @ T(0, -0.00025, 0) @ S(*sc)))
        k += 1
        if k >= n:
            break
    return merge(ms)


def pip_hits(rng, samples, carriers, rate, t0, t1, dur, prefix, eye_only_after=None, extra=(), face=None):
    """Drops hitting Pip between t0 and t1 at `rate` per second (Poisson-ish, stratified)."""
    nodes = []; tracks = []
    n = int(round(rate * (t1 - t0)))
    times = list(np.sort(t0 + (np.arange(n) + rng.uniform(0.1, 0.9, n)) * (t1 - t0) / max(n, 1))) + [e[0] for e in extra]
    fps_sub = 96.0

    def frame_at(car, t):
        i = int(round(t * fps_sub)); i = min(max(i, 0), len(samples) - 1)
        W = samples[i][2]
        return W["body"] if car == "body" else W["dome"]
    # most drops land where the camera can see them: keep the points whose normal faces the lens
    pts = []
    for c, lp, ln in pip_hit_points(rng, n * 6):
        if len(pts) >= n:
            break
        if face is not None:
            M = frame_at(c, t0)
            p = (M @ np.r_[lp, 1])[:3]; nn = np.linalg.inv(M[:3, :3]).T @ ln; nn /= np.linalg.norm(nn)
            v = np.asarray(face, float) - p; v /= np.linalg.norm(v)
            if np.dot(nn, v) < 0.2 and rng.uniform() < 0.85:
                continue
        pts.append((c, lp, ln))
    pts += [e[1] for e in extra]
    for k, (th, (car, lp, ln)) in enumerate(zip(times, pts)):
        def hit_fn(t, car=car, lp=lp, ln=ln):
            M = frame_at(car, t)
            p = (M @ np.r_[lp, 1])[:3]
            nn = np.linalg.inv(M[:3, :3]).T @ ln; nn /= np.linalg.norm(nn)
            return p, nn, (lambda tt: frame_at(car, tt))
        big = 2.2 if car == "body" else 1.5
        nd, tr = drop_event(rng, f"{prefix}{k}", float(th), hit_fn, dur, n_spray=int(rng.integers(7, 11)), size=big * rng.uniform(0.85, 1.15), spray_speed=0.7,
                            bead_life=rng.uniform(0.5, 1.2) if car == "body" else None)
        nodes += nd; tracks += tr
    return nodes, tracks


# ------------------------------------------------------------------ ground: crowns on cobbles, rings in puddles, drips
PUDDLES = ((0.35, -1.6, 0.32), (-0.55, -4.2, 0.45), (0.6, -6.5, 0.5), (-0.2, 0.6, 0.3), (-0.45, -3.5, 0.28),
           (0.9, -3.9, 0.35), (-0.9, -8.5, 0.55), (0.3, -11.0, 0.6), (-1.2, -1.0, 0.25))
PUDDLE_Y = 0.0215


def ripples(rng, region, rate, dur, prefix):
    """Rings spreading on the puddles inside region (x0, x1, z0, z1)."""
    nodes = []; tracks = []
    x0, x1, z0, z1 = region
    pz = [p for p in PUDDLES if x0 < p[0] < x1 and z0 < p[1] < z1]
    if not pz:
        return nodes, tracks
    area = sum(math.pi * p[2] * p[2] * 0.7 for p in pz)
    n = int(rate * area * dur)
    for k in range(n):
        cx, cz, r = pz[int(rng.integers(len(pz)))]
        a = rng.uniform(0, 2 * math.pi); rr = r * 0.75 * math.sqrt(rng.uniform())
        c = np.array([cx + rr * math.cos(a), PUDDLE_Y + 0.0004, cz + rr * math.sin(a) * 0.7])
        t0 = rng.uniform(-0.4, dur)
        life = rng.uniform(0.55, 0.85)
        Rmax = rng.uniform(0.035, 0.07)
        keys = []
        for t in samp(max(t0, 0.0), min(t0 + life, dur), 48.0):
            u = min(max((t - t0) / life, 0.0), 1.0)
            R = 0.004 + Rmax * (1 - (1 - u) ** 2)
            h = 0.0016 * (1 - u) ** 1.5 / 0.015
            keys.append((t, T(*c) @ S(R, max(h, 1e-4), R)))
        if len(keys) > 1:
            nd, tr = keyed_node(f"{prefix}{k}", "ripple", "water", keys, dur)
            nodes.append(nd); tracks += tr
    return nodes, tracks


def ground_splashes(rng, region, rate, dur, prefix, ground_fn):
    """Little crowns where drops hit the cobbles near the camera."""
    nodes = []; tracks = []
    x0, x1, z0, z1 = region
    n = int(rate * (x1 - x0) * (z1 - z0) * dur)
    for k in range(n):
        x, z = rng.uniform(x0, x1), rng.uniform(z0, z1)
        y = ground_fn(x, z)
        th = rng.uniform(0.05, dur)
        p = np.array([x, y, z])
        nd, tr = drop_event(rng, f"{prefix}{k}", th, lambda t, p=p: (p, np.array([0, 1.0, 0]), None), dur,
                            n_spray=int(rng.integers(3, 6)), size=rng.uniform(0.8, 1.1), spray_speed=0.8, bead_life=0.25, ground=y - 0.002)
        nodes += nd; tracks += tr
    return nodes, tracks


def drips(rng, sources, dur, prefix, ground_fn):
    """Drops gathering and falling from sills, the lamp arm, the washing line: sources = [(point, period)]."""
    nodes = []; tracks = []
    k = 0
    for (p, period) in sources:
        p = np.asarray(p, float)
        t = rng.uniform(0, period)
        while t < dur + 0.3:
            # fall from p (gravity from rest), hit the ground below
            y_g = ground_fn(p[0], p[2])
            fall_t = math.sqrt(2 * max(p[1] - y_g, 0.01) / G)
            keys = []
            r = 0.0016
            for tt in samp(t, min(t + fall_t, dur), 192.0):
                u = tt - t
                q = p + np.array([0, -0.5 * G * u * u, 0])
                vel = np.array([0, -G * u - 0.01, 0])
                keys.append((tt, T(*q) @ rot_y_to(-vel) @ S(r, r * (1.2 + min(u * 3, 0.6)), r)))
            if len(keys) > 1 and keys[0][0] < dur:
                nd, tr = keyed_node(f"{prefix}{k}", "drop", "water", keys, dur)
                nodes.append(nd); tracks += tr
            th = t + fall_t
            if th < dur:
                hp = np.array([p[0], y_g, p[2]])
                nd, tr = drop_event(rng, f"{prefix}{k}h", th, lambda tt, hp=hp: (hp, np.array([0, 1.0, 0]), None), dur,
                                    n_spray=5, size=1.3, spray_speed=1.4, bead_life=0.2, ground=y_g - 0.002)
                # the splash's own falling drop duplicates ours: drop it (first node is the drop)
                if nd and nd[0]["name"].endswith("_drop"):
                    nm = nd[0]["name"]; nd = nd[1:]; tr = [x for x in tr if x["path"][1] != nm]
                nodes += nd; tracks += tr
            t += period * rng.uniform(0.8, 1.25)
            k += 1
    return nodes, tracks
