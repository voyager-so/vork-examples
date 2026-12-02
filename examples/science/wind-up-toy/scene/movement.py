"""Clank's clockwork: a small movement (mainspring barrel, three wheels with pinions, an escape wheel, an anchor and a
short pendulum) on a brass back plate. Everything is laid out in millimetres in the plate's frame (XY plane, arbors
along +Z, viewer at +Z) and scaled to metres by the caller.

Kinematics are real: every wheel/pinion pair meshes at the right centre distance with teeth phased into gaps, and the
whole train turns from one escape-wheel angle. The anchor's pallets sit on the escape wheel's tooth circle.
"""
import math
import numpy as np
from mesh import Mesh, merge, T, S, Rx, Ry, Rz, tube, revolve, rounded_box, sphere, torus, recompute_normals

MOD = 0.62                      # gear module (mm)
PLATE = (54.0, 78.0)            # back plate size (mm), centred on the origin
TH = 0.8                        # wheel thickness (mm)


# ------------------------------------------------------------------ outline extrusion
def _norm2(P, closed=True):
    d = np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0)
    n = np.c_[d[:, 1], -d[:, 0]]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _strip(A, B, closed=True):
    """Quad strip between two (K,3) rows; returns a Mesh with its own vertices and smooth normals along the strip."""
    K = len(A)
    P = np.vstack([A, B])
    j = np.arange(K if closed else K - 1); j1 = (j + 1) % K
    idx = np.stack([j, j1, K + j1, j, K + j1, K + j], -1).reshape(-1)
    return recompute_normals(Mesh(P, None, np.zeros((2 * K, 2)), idx))


def _fan(C, ring):
    P = np.vstack([C, ring]); K = len(ring)
    j = np.arange(K)
    idx = np.stack([np.zeros(K, int), 1 + j, 1 + (j + 1) % K], -1).reshape(-1)
    return recompute_normals(Mesh(P, None, np.zeros((K + 1, 2)), idx))


def _orient(m, outward):
    """Flip a strip so its normals agree with `outward` (K,3 or 3) on average."""
    f = m.idx.reshape(-1, 3); p = m.p
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    o = np.asarray(outward, float)
    if o.ndim == 2:
        o = o[f[:, 0] % len(o)]
    if np.sum(fn * o) < 0:
        m.idx = f[:, ::-1].reshape(-1).copy()
        m.n = -m.n
    return m


def extrude(outer, inner=None, z0=0.0, z1=1.0, c=0.1):
    """Extrude a closed 2D outline (K,2), optionally with a hole `inner` (K,2, same sampling), from z0 to z1 with a
    chamfer c on every edge. Separate strips give crisp edges between faces."""
    c = min(c, 0.3 * (z1 - z0))
    no = _norm2(outer)
    # make the outline normal point outward (away from the centroid)
    if np.sum(no * (outer - outer.mean(0))) < 0:
        no = -no
    oi = outer - c * no
    parts = []
    Z = lambda P, z: np.c_[P, np.full(len(P), z)]
    out3 = lambda: np.c_[no, np.zeros(len(no))]
    parts.append(_orient(_strip(Z(outer, z0 + c), Z(outer, z1 - c)), out3()))
    parts.append(_orient(_strip(Z(outer, z1 - c), Z(oi, z1)), out3() + [0, 0, 1]))
    parts.append(_orient(_strip(Z(outer, z0 + c), Z(oi, z0)), out3() - [0, 0, 1]))
    if inner is None:
        cen = outer.mean(0)
        parts.append(_orient(_fan(np.r_[cen, z1], Z(oi, z1)), [0, 0, 1]))
        parts.append(_orient(_fan(np.r_[cen, z0], Z(oi, z0)), [0, 0, -1]))
    else:
        ni = _norm2(inner)
        if np.sum(ni * (inner - inner.mean(0))) > 0:
            ni = -ni                                   # point into the hole
        ii = inner - c * ni
        in3 = np.c_[ni, np.zeros(len(ni))]
        parts.append(_orient(_strip(Z(inner, z0 + c), Z(inner, z1 - c)), in3))
        parts.append(_orient(_strip(Z(inner, z1 - c), Z(ii, z1)), in3 + [0, 0, 1]))
        parts.append(_orient(_strip(Z(inner, z0 + c), Z(ii, z0)), in3 - [0, 0, 1]))
        parts.append(_orient(_strip(Z(oi, z1), Z(ii, z1)), [0, 0, 1]))
        parts.append(_orient(_strip(Z(oi, z0), Z(ii, z0)), [0, 0, -1]))
    m = merge(parts)
    m.uv = m.p[:, :2].astype(np.float32) * 0.1
    return m


def circle(r, K):
    th = np.linspace(0, 2 * math.pi, K, endpoint=False)
    return np.c_[r * np.cos(th), r * np.sin(th)]


def rrect(w, h, r, K=256):
    """Rounded rectangle outline (centred), K samples by angle (star-shaped, so it pairs with an offset copy)."""
    th = np.linspace(0, 2 * math.pi, K, endpoint=False)
    # superellipse-ish via clamped corner circles, sampled by angle from the centre
    pts = []
    for t in th:
        d = np.array([math.cos(t), math.sin(t)])
        lo, hi = 0.0, max(w, h)
        for _ in range(40):
            mid = 0.5 * (lo + hi); p = d * mid
            q = np.abs(p) - np.array([w / 2 - r, h / 2 - r])
            sd = np.linalg.norm(np.maximum(q, 0)) + min(max(q[0], q[1]), 0) - r
            lo, hi = (mid, hi) if sd < 0 else (lo, mid)
        pts.append(d * lo)
    return np.array(pts)


# ------------------------------------------------------------------ toothed outlines
def gear_r(N, th, phase=0.0, mod=MOD):
    """Rounded spur-gear tooth outline: radius at angle th. A tooth is centred at angle `phase`."""
    rp = mod * N / 2
    ph = N * (th - phase)
    g = np.clip((np.cos(ph) + 0.18) / 0.62, 0, 1)
    g = g * g * (3 - 2 * g)
    return rp - 1.25 * mod + 2.25 * mod * g


def escape_r(N, R, th, phase=0.0, depth=None):
    """Ratchet teeth for clockwise rotation (angle decreasing): radial locking face on the leading (lower-angle) side,
    a long sloping back. Tip at `phase`."""
    depth = depth or 0.3 * R
    u = ((th - phase) / (2 * math.pi / N)) % 1.0       # 0 at the tip, increasing backwards (anticlockwise)
    back = np.clip(1 - u / 0.62, 0, 1) ** 1.3
    face = np.clip((u - 0.93) / 0.07, 0, 1)            # rising to the next tip
    s = np.maximum(back, face ** 2)
    # soften the tip a touch
    return R - depth + depth * s - 0.04 * depth * np.exp(-((u - 0.0) / 0.03) ** 2)


def toothed(rfun, r_in, z0, z1, K, c=0.08):
    th = np.linspace(0, 2 * math.pi, K, endpoint=False)
    r = rfun(th)
    outer = np.c_[r * np.cos(th), r * np.sin(th)]
    inner = None if r_in <= 0 else np.c_[r_in * np.cos(th), r_in * np.sin(th)]
    return extrude(outer, inner, z0, z1, c)


def spoked_wheel(rfun, r_rim_in, r_hub, r_bore, nspoke, z0, z1, K, spoke_w=None, c=0.08):
    """Wheel with a toothed rim, crossings (spokes) and a hub. Spokes are slimmer than the rim (crossed-out wheel)."""
    rim = toothed(rfun, r_rim_in, z0, z1, K, c)
    hub = extrude(circle(r_hub, 64), circle(r_bore, 64) if r_bore > 0 else None, z0 - 0.15, z1 + 0.15, c)
    sw = spoke_w or 0.22 * r_rim_in
    sp = []
    for k in range(nspoke):
        a = 2 * math.pi * k / nspoke
        L = r_rim_in - r_hub + 0.3
        b = rounded_box((L, sw, (z1 - z0) * 0.8), min(sw, (z1 - z0) * 0.8) * 0.35, seg=3)
        sp.append(b.xf(Rz(a) @ T(r_hub + L / 2 - 0.15, 0, (z0 + z1) / 2)))
    return merge([rim, hub] + sp)


# ------------------------------------------------------------------ the mainspring
def ribbon(path2d, t, z0, z1, c=0.03, split=False):
    """A thin strip of steel along an open 2D path: two offset walls, top and bottom edges, end caps.
    split=True returns (walls and caps, top edge) so the edge can glow on its own."""
    P = np.asarray(path2d, float)
    n = _norm2(P, closed=False)
    A = P + n * t / 2; B = P - n * t / 2
    Z = lambda Q, z: np.c_[Q, np.full(len(Q), z)]
    parts = [
        _orient(_strip(Z(A, z0), Z(A, z1), closed=False), np.c_[n, np.zeros(len(n))]),
        _orient(_strip(Z(B, z0), Z(B, z1), closed=False), np.c_[-n, np.zeros(len(n))]),
        _orient(_strip(Z(A, z1), Z(B, z1), closed=False), [0, 0, 1]),
        _orient(_strip(Z(A, z0), Z(B, z0), closed=False), [0, 0, -1]),
    ]
    for e, sgn in ((0, -1), (-1, 1)):
        d = P[e] - P[e - sgn] if e == -1 else P[0] - P[1]
        cap = _strip(Z(np.array([A[e], B[e]]), z0), Z(np.array([A[e], B[e]]), z1), closed=False)
        parts.append(_orient(cap, np.r_[d / np.linalg.norm(d), 0]))
    if split:
        top = parts.pop(2)
        m = merge(parts)
        m.uv = np.zeros((len(m.p), 2), np.float32); top.uv = np.zeros((len(top.p), 2), np.float32)
        return m, top
    m = merge(parts)
    m.uv = np.c_[np.linspace(0, 1, len(m.p)), m.p[:, 2]].astype(np.float32)
    return m


def spring_path(wind, r_arbor=1.7, r_wall=8.6, turns=11, t=0.2, gap=0.06):
    """Spiral of the mainspring. wind=1: coiled tight round the arbor with the outer end running out to the barrel
    wall; wind=0: run down, the coils lying against the wall and the inner end running in to the arbor."""
    pitch = t + gap
    if wind >= 0.5:
        r0 = r_arbor; r1 = r_arbor + turns * pitch
    else:
        r1 = r_wall; r0 = r_wall - turns * pitch
    w = abs(wind - 0.5) * 2                     # 0 .. 1 how settled the coil is
    th = np.linspace(0, turns * 2 * math.pi, int(turns * 90))
    r = r0 + (r1 - r0) * th / th[-1]
    coil = np.c_[r * np.cos(-th), r * np.sin(-th)]
    if wind >= 0.5:
        # outer end: a loose arc out to the hook on the wall
        a0 = -th[-1]
        a = np.linspace(a0, a0 - 1.6 * math.pi, 140)
        rr = r1 + (r_wall - r1) * (np.linspace(0, 1, 140) ** 0.8)
        tail = np.c_[rr * np.cos(a), rr * np.sin(a)]
        return np.vstack([coil, tail[1:]])
    a0 = 0.0
    a = np.linspace(a0 + 1.6 * math.pi, a0, 140)
    rr = r_arbor + (r0 - r_arbor) * (np.linspace(0, 1, 140) ** 1.2)
    head = np.c_[rr * np.cos(a), rr * np.sin(a)]
    return np.vstack([head[:-1], coil])


# ------------------------------------------------------------------ layout
class Movement:
    """Layout and kinematics of the train. Positions in mm, plate frame."""

    def __init__(self):
        # (name, wheel teeth, next pinion leaves, direction (deg) from this arbor to the next)
        self.stages = [("barrel", 40, 7, -58), ("wheel2", 32, 7, -150), ("wheel3", 28, 6, -30),
                       ("wheel4", 24, 6, -128)]
        self.esc_N, self.esc_R = 15, 6.6
        C = {"barrel": np.array([-3.0, 22.0])}
        Z = {"barrel": (0.3, 1.1)}
        names = [s[0] for s in self.stages] + ["escape"]
        self.wheelN = {s[0]: s[1] for s in self.stages}
        self.pinN = {}
        zlev = [(0.3, 1.1), (3.6, 4.4), (4.9, 5.7), (6.2, 7.0), (7.5, 8.3)]
        for k, (nm, N, npin, ang) in enumerate(self.stages):
            nxt = names[k + 1]
            self.pinN[nxt] = npin
            d = MOD * N / 2 + MOD * npin / 2
            a = math.radians(ang)
            C[nxt] = C[nm] + d * np.array([math.cos(a), math.sin(a)])
            Z[nxt] = zlev[k + 1]
        self.C = C; self.Z = Z; self.names = names
        Ce = C["escape"]
        # anchor below the escape wheel, pallets spanning 3.5 teeth
        self.span = 3.5 * 2 * math.pi / self.esc_N
        self.pivot = Ce + np.array([0, -self.esc_R / math.cos(self.span / 2) - 0.4])
        self.pend_len = 14.0
        # phases so that meshing teeth interleave at rest (angle 0 of the escape wheel)
        self.phase = {"barrel": 0.0}
        for k, (nm, N, npin, ang) in enumerate(self.stages):
            nxt = names[k + 1]
            a = math.radians(ang)
            # wheel `nm` tooth centred on the line of centres at phase+..., pinion gap there
            tooth_w = self.phase[nm] + 2 * math.pi * round((a - self.phase[nm]) * N / (2 * math.pi)) / N
            off = a - tooth_w                           # how far the wheel's nearest tooth is from the centre line
            # pinion gap must face back toward the wheel (angle a+pi), rotated by the mesh coupling
            back = a + math.pi
            self.phase[nxt] = back + math.pi / npin + off * N / npin
        self.ratio = {"escape": 1.0}
        for k in range(len(names) - 2, -1, -1):
            nm = names[k]; nxt = names[k + 1]
            self.ratio[nm] = -self.ratio[nxt] * self.pinN[nxt] / self.wheelN[nm]

    def angle(self, name, esc_angle):
        """Rotation of an arbor (about +Z) for an escape-wheel rotation esc_angle (clockwise is negative)."""
        return self.ratio[name] * esc_angle

    def report(self):
        """Clearances between wheels that are not meant to touch (same z band, overlapping in plan) and arbors
        passing through wheels."""
        tips = {nm: MOD * N / 2 + MOD for nm, N in self.wheelN.items()}
        tips["escape"] = self.esc_R
        tips["barrel"] = max(tips["barrel"], 9.4)
        out = []
        nm = self.names
        for i, a in enumerate(nm):
            for j, b in enumerate(nm):
                if j <= i:
                    continue
                d = np.linalg.norm(self.C[a] - self.C[b])
                za, zb = self.Z[a], self.Z[b]
                if a == "barrel":
                    za = (0.3, 3.0)
                zo = min(za[1], zb[1]) > max(za[0], zb[0])
                if j == i + 1:
                    continue
                if zo and d < tips[a] + tips[b]:
                    out.append(f"COLLIDE {a}-{b} d={d:.2f} < {tips[a] + tips[b]:.2f}")
                # arbor of the higher stage passing through the lower wheel
                hi, lo = (b, a) if self.Z[b][0] > self.Z[a][0] else (a, b)
                if d < tips[lo] + 0.5 and j != i + 1:
                    out.append(f"ARBOR {hi} through {lo} d={d:.2f} r={tips[lo]:.2f}")
        xs = np.array([self.C[n] for n in nm])
        out.append(f"extent x {xs[:, 0].min() - 10:.1f}..{xs[:, 0].max() + 10:.1f}  y {self.pivot[1] - self.pend_len - 4:.1f}..{xs[:, 1].max() + 10:.1f}")
        return out


def pinion_mesh(npin, phase, z0, z1, K=None):
    K = K or npin * 36
    return toothed(lambda th: gear_r(npin, th, phase), 0, z0, z1, K, c=0.05)


def anchor_mesh(mv):
    """Anchor in its own frame (pivot at the origin, rest position): arms up to the two pallets, a hub, the crutch
    down to the pendulum. Returns (steel arms+hub, ruby pallets)."""
    Ce = mv.C["escape"] - mv.pivot
    zc = 0.5 * (mv.Z["escape"][0] + mv.Z["escape"][1])
    arms, pals = [], []
    h = 0.7
    for s in (-1, 1):
        a = -math.pi / 2 + s * mv.span / 2                    # contact angle on the wheel (from its centre)
        tip = Ce + mv.esc_R * np.array([math.cos(a), math.sin(a)])
        # arm: a curved, flattened sweep from the hub out and up to just outside the tooth circle
        mid = 0.5 * tip + np.array([s * 1.3, -0.3])
        base_out = tip + 0.9 * (tip - Ce) / np.linalg.norm(tip - Ce)
        pts = np.array([[0, 0], mid, base_out])
        from mesh import catmull
        path = catmull(pts, 8)
        P3 = np.c_[path, np.full(len(path), zc)]
        arms.append(tube(P3, 0.55, segs=16, radii=np.linspace(0.75, 0.5, len(P3))).xf(T(0, 0, zc) @ S(1, 1, 0.75) @ T(0, 0, -zc)))
        # pallet: a ruby block, long axis along the radius of the wheel, its inner end between the teeth
        rd = (tip - Ce) / np.linalg.norm(tip - Ce)
        cen = tip + rd * 0.1
        ang = math.atan2(rd[1], rd[0])
        pal = rounded_box((2.0, 0.9, 0.95), 0.18, seg=3).xf(T(cen[0], cen[1], zc) @ Rz(ang) @ T(-0.25, 0, 0))
        pals.append(pal)
    hub = revolve([(0, -0.7), (1.3, -0.7), (1.4, -0.45), (1.4, 0.45), (1.3, 0.7), (0, 0.7)], segs=48).xf(T(0, 0, zc) @ Rx(math.pi / 2))
    return merge(arms + [hub]), merge(pals)


def pendulum_mesh(mv):
    zc = 0.5 * (mv.Z["escape"][0] + mv.Z["escape"][1]) - 1.4
    rod = tube([[0, 0, zc], [0, -mv.pend_len, zc]], 0.32, segs=16)
    crutch = tube([[0, 0, zc], [0, 0, zc + 1.4]], 0.35, segs=16)
    bob = sphere(3.0, 64, 32, scale=(1, 1, 0.38)).xf(T(0, -mv.pend_len, zc))
    return merge([rod, crutch]), bob


def build_parts(mv, wind=1.0):
    """{part: (mesh in plate frame mm, material, arbor name or None)} for the whole movement."""
    P = {}
    # plate
    P["plate"] = (extrude(rrect(PLATE[0], PLATE[1], 10, 256), None, -1.4, 0.0, c=0.35), "plate", None)
    # barrel: floor, drum wall with teeth at its base, a hooked arbor in the middle
    Cb = (0, 0)
    Nb = mv.wheelN["barrel"]
    z0, z1 = 0.3, 1.1
    rw = MOD * Nb / 2 - 1.25 * MOD - 0.7                # drum outer radius
    teeth = toothed(lambda th: gear_r(Nb, th, mv.phase["barrel"]), rw - 0.5, z0, z1, Nb * 24, c=0.07)
    drum = extrude(circle(rw, 192), circle(rw - 0.5, 192), z0, 3.0, c=0.12)
    floor = extrude(circle(rw - 0.45, 192), None, z0, z0 + 0.25, c=0.05)
    P["barrel"] = (merge([teeth, drum, floor]), "brass", "barrel")
    P["barrel_arbor"] = (merge([extrude(circle(1.6, 64), None, z0, 3.4, c=0.15),
                                extrude(circle(0.6, 32), None, 3.4, 4.6, c=0.1)]), "steel", "barrel_arbor")
    sw, se = ribbon(spring_path(wind, r_wall=rw - 0.65, turns=8, t=0.3, gap=0.26), 0.3, z0 + 0.35, 2.75, split=True)
    P["spring"] = (sw, "bluesteel", "spring")
    P["spring_edge"] = (se, "spring", "spring")
    # wheels with pinions and arbors
    for k, nm in enumerate(mv.names[1:]):
        z0, z1 = mv.Z[nm]
        prev = mv.names[k]
        pz0, pz1 = mv.Z[prev]
        npin = mv.pinN[nm]
        pin = pinion_mesh(npin, mv.phase[nm], pz0 - 0.2, pz1 + 0.2)
        arb = merge([extrude(circle(0.45, 32), None, -0.2, z1 + 0.9, c=0.1),
                     sphere(0.45, 24, 12).xf(T(0, 0, z1 + 0.9))])
        if nm == "escape":
            wheel = spoked_wheel(lambda th: escape_r(mv.esc_N, mv.esc_R, th, 0.0), mv.esc_R - 2.3, 1.1, 0.0, 4, z0, z1,
                                 mv.esc_N * 48, spoke_w=0.7, c=0.07)
        else:
            N = mv.wheelN[nm]
            rp = MOD * N / 2
            wheel = spoked_wheel(lambda th, N=N, ph=mv.phase[nm]: gear_r(N, th, ph), rp - 1.25 * MOD - 1.0,
                                 1.3, 0.0, 5 if N > 34 else 4, z0, z1, N * 28)
        P[nm] = (merge([wheel]), "brass", nm)
        P[nm + "_pinion"] = (merge([pin, arb]), "steel", nm)
    # jewels and chatons on the plate at each arbor, and at the anchor pivot
    jw, ch = [], []
    for nm in mv.names + ["anchor"]:
        c = mv.pivot if nm == "anchor" else mv.C[nm]
        ch.append(revolve([(0, 0), (1.25, 0), (1.3, 0.25), (1.1, 0.42), (0.5, 0.45)], segs=48).xf(T(c[0], c[1], 0) @ Rx(math.pi / 2)))
        jw.append(sphere(0.62, 32, 16, scale=(1, 1, 0.45)).xf(T(c[0], c[1], 0.42)))
    P["chatons"] = (merge(ch), "gold", None)
    P["jewels"] = (merge(jw), "ruby", None)
    # blued screws at the plate corners, with slots
    sc = []
    for x, y in ((-PLATE[0] / 2 + 5, PLATE[1] / 2 - 5), (PLATE[0] / 2 - 5, PLATE[1] / 2 - 5), (-PLATE[0] / 2 + 5, -PLATE[1] / 2 + 5), (PLATE[0] / 2 - 5, -PLATE[1] / 2 + 5)):
        head = revolve([(0, 0), (1.5, 0), (1.5, 0.35), (1.2, 0.65), (0, 0.72)], segs=48)
        sc.append(head.xf(T(x, y, 0) @ Rx(math.pi / 2)))
    P["screws"] = (merge(sc), "blued", None)
    # anchor (in the pivot frame) and pendulum
    arms, pals = anchor_mesh(mv)
    P["anchor"] = (arms, "steel", "anchor")
    P["pallets"] = (pals, "ruby", "anchor")
    rod, bob = pendulum_mesh(mv)
    P["pend_rod"] = (rod, "steel", "anchor")
    P["pend_bob"] = (bob, "brass", "anchor")
    # pillar bridge for the anchor pivot (a small cock) and for the escape arbor tip
    return P


def arbor_matrix(mv, name, esc_angle, anchor_angle, scale=1.0):
    """Placement of a part (in mm, plate frame) for this pose, before the caller's plate->world matrix."""
    if name is None:
        return np.eye(4)
    if name in ("barrel", "barrel_arbor", "spring", "spring_edge"):
        c = mv.C["barrel"]; a = mv.angle("barrel", esc_angle)
        if name in ("spring", "spring_edge"):
            a = 0.0                                     # the coil shape carries the wind; the outer end is fixed
        if name == "barrel_arbor":
            a = 0.0
        return T(c[0], c[1], 0) @ Rz(a)
    if name == "anchor":
        return T(mv.pivot[0], mv.pivot[1], 0) @ Rz(anchor_angle)
    c = mv.C[name]
    return T(c[0], c[1], 0) @ Rz(mv.angle(name, esc_angle))


def locked_pose(mv, beat=0, frac=0.0):
    """(escape angle, anchor angle) for beat `beat` (0, 1, 2, ...) and `frac` through the swing toward the next
    beat. A tooth rests on a pallet while the anchor swings; the wheel advances half a tooth per beat."""
    step = 2 * math.pi / mv.esc_N / 2
    amp = 0.085
    # anchor swings between -amp and +amp; release at the end of each swing, the wheel drops half a tooth quickly
    sgn = 1 if beat % 2 == 0 else -1
    anchor = sgn * amp * math.cos(math.pi * frac)
    drop = 1 / (1 + math.exp(-(frac - 0.5) * 30))
    esc = -(beat + drop) * step + LOCK_PHASE
    return esc, anchor


LOCK_PHASE = 0.09            # tooth tip resting on the exit pallet's locking face


def materials(sc, spring_glow=6.0):
    from common import save_gray
    from noise import spectral
    # perlage: overlapping circular graining on the plate, as a roughness/brightness image
    n = 1024
    y, x = np.mgrid[0:n, 0:n] / n
    img = np.full((n, n), 0.5)
    step = 1 / 14
    rad = 0.75 * step
    for j, cy in enumerate(np.arange(-0.5, 15) * step):
        for i, cx in enumerate(np.arange(-0.5, 15) * step):
            ox = cx + (0.5 * step if j % 2 else 0)
            dx = (x - ox + 0.5) % 1 - 0.5; dy = (y - cy + 0.5) % 1 - 0.5
            r = np.sqrt(dx * dx + dy * dy)
            m = r < rad
            ring = 0.5 + 0.5 * np.sin(r / rad * 70 + np.arctan2(dy, dx) * 2)
            img = np.where(m, 0.25 + 0.5 * ring * (0.6 + 0.4 * r / rad), img)
    img = np.clip(img, 0, 1)
    sc.image("perlage", dict(save_gray("perlage", 0.16 + 0.16 * img), wrap_s="repeat", wrap_t="repeat"))
    sc.mat("plate", {"base_color": [0.42, 0.27, 0.12], "base_metalness": 1.0, "specular_roughness": {"image": "perlage"}})
    sc.mat("brass", {"base_color": [0.92, 0.7, 0.36], "base_metalness": 1.0, "specular_roughness": 0.18})
    sc.mat("gold", {"base_color": [0.95, 0.75, 0.4], "base_metalness": 1.0, "specular_roughness": 0.12})
    sc.mat("steel", {"base_color": [0.82, 0.83, 0.85], "base_metalness": 1.0, "specular_roughness": 0.12})
    sc.mat("blued", {"base_color": [0.12, 0.2, 0.62], "base_metalness": 1.0, "specular_roughness": 0.18,
                     "thin_film_weight": 0.0})
    sc.mat("ruby", {"base_color": [0.55, 0.02, 0.04], "specular_roughness": 0.05, "coat_weight": 1.0,
                    "coat_roughness": 0.02, "subsurface_weight": 0.4, "subsurface_color": [0.9, 0.08, 0.1],
                    "subsurface_radius": 0.3})
    sc.mat("bluesteel", {"base_color": [0.1, 0.16, 0.35], "base_metalness": 1.0, "specular_roughness": 0.25})
    sc.mat("spring", {"base_color": [0.1, 0.5, 0.7], "specular_roughness": 0.4,
                      "emission_color": [0.1, 0.75, 1.0], "emission_luminance": float(spring_glow)})


if __name__ == "__main__":
    mv = Movement()
    for k, v in mv.C.items():
        print(k, np.round(v, 2), mv.Z[k], "ratio %.4f" % mv.ratio[k])
    print("pivot", mv.pivot)
    print("\n".join(mv.report()))
