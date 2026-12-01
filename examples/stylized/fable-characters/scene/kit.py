"""Tiny rig + skinned-mesh toolkit that writes vork scene nodes.
Rest pose: every joint has identity rotation, so rest world matrix = translation.
All geometry is authored in world rest space and skinned to joints."""
import math

import numpy as np

X = np.array([1., 0, 0]); Y = np.array([0, 1., 0]); Z = np.array([0, 0, 1.])
FPS = 30
DUR = 3
KEY_COUNT = FPS * DUR + 1
TAU = 2 * math.pi


def v3(*a):
    return np.array(a, dtype=float)


def norm(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def qaxis(axis, ang):
    a = norm(axis) * math.sin(ang / 2)
    return np.array([a[0], a[1], a[2], math.cos(ang / 2)])


def rx(a): return qaxis(X, a)
def ry(a): return qaxis(Y, a)
def rz(a): return qaxis(Z, a)
QI = np.array([0, 0, 0, 1.])


def qmul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def q(*qs):
    r = QI
    for x in qs:
        r = qmul(r, x)
    return r


def qinv(a):
    return np.array([-a[0], -a[1], -a[2], a[3]])


def q2m(a):
    x, y, z, w = a
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def m2q(m):
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1) * 2
        r = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        r = [s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        r = [(m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        r = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s]
    r = np.array(r)
    return r / np.linalg.norm(r)


def qrot(a, v):
    return q2m(a) @ np.asarray(v, float)


def frame_to_q(xa=None, ya=None, za=None):
    """rotation whose columns are the given axes (two given, third derived)."""
    if xa is None: xa = np.cross(ya, za)
    if ya is None: ya = np.cross(za, xa)
    if za is None: za = np.cross(xa, ya)
    xa = norm(xa); ya = norm(ya - xa * np.dot(xa, ya)); za = np.cross(xa, ya)
    return m2q(np.stack([xa, ya, za], axis=1))


def q_from_to(a, b):
    a = norm(a); b = norm(b)
    c = np.cross(a, b); d = float(np.dot(a, b))
    if d < -0.99999:
        ax = np.cross(a, X) if abs(a[0]) < 0.9 else np.cross(a, Y)
        return qaxis(ax, math.pi)
    r = np.array([c[0], c[1], c[2], 1 + d])
    return r / np.linalg.norm(r)


def smooth(x):
    x = min(1., max(0., x))
    return x * x * (3 - 2 * x)


def lerp(a, b, f): return a + (b - a) * f


def ik2(root, target, l1, l2, pole):
    d = np.asarray(target, float) - root
    L = np.linalg.norm(d)
    L = min(max(L, abs(l1 - l2) + 1e-3), (l1 + l2) * 0.9995)
    dr = norm(d)
    a = (l1 * l1 - l2 * l2 + L * L) / (2 * L)
    h = math.sqrt(max(l1 * l1 - a * a, 0))
    pp = norm(pole - dr * np.dot(pole, dr))
    mid = root + dr * a + pp * h
    end = root + dr * L
    return mid, end, pp


def fbm(p, f=1.0, seed=0.0):
    """cheap smooth pseudo-noise in [-1,1], vectorised over (n,3)."""
    p = np.asarray(p, float) * f
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    s = seed * 12.9898
    n = (np.sin(1.7 * x + 2.3 * y + 1.1 * z + s) * np.cos(2.1 * y - 1.3 * z + 0.7 * x + 1.3 + s)
         + 0.5 * np.sin(3.9 * x - 2.7 * z + 4.1 * y + 2.1 + s) * np.cos(4.3 * z + 3.1 * x - 1.9 * y + s)
         + 0.25 * np.sin(8.3 * x + 7.1 * y - 6.7 * z + 0.3 + s) * np.cos(7.7 * y + 9.1 * z + 5.9 * x + s))
    return n / 1.75


class Rig:
    def __init__(self, prefix):
        self.prefix = prefix
        self.names = []; self.parent = []; self.pos = []; self.idx = {}

    def add(self, name, parent, pos):
        self.idx[name] = len(self.names)
        self.names.append(name)
        self.parent.append(self.idx[parent] if parent is not None else -1)
        self.pos.append(np.array(pos, float))
        return name

    def p(self, name): return self.pos[self.idx[name]]

    def local_rest(self, i):
        pa = self.parent[i]
        return self.pos[i] - (self.pos[pa] if pa >= 0 else 0)


class Pose:
    def __init__(self, rig):
        self.rig = rig; self.rot = {}; self.tr = {}; self.sc = {}

    def wrot(self, name):
        i = self.rig.idx[name]; chain = []
        while i >= 0:
            chain.append(i); i = self.rig.parent[i]
        r = QI
        for i in reversed(chain):
            r = qmul(r, self.rot.get(self.rig.names[i], QI))
        return r

    def set(self, name, qq): self.rot[name] = qq

    def setw(self, name, qworld):
        i = self.rig.idx[name]; pa = self.rig.parent[i]
        pw = self.wrot(self.rig.names[pa]) if pa >= 0 else QI
        self.rot[name] = qmul(qinv(pw), qworld)

    def move(self, name, offset):
        """local translation = rest local + offset"""
        i = self.rig.idx[name]
        self.tr[name] = self.rig.local_rest(i) + np.asarray(offset, float)

    def scale(self, name, s): self.sc[name] = np.asarray(s, float) * np.ones(3)

    def fk(self):
        rig = self.rig; n = len(rig.names)
        M = [None] * n
        for i in range(n):
            nm = rig.names[i]
            m = np.eye(4)
            m[:3, :3] = q2m(self.rot.get(nm, QI)) * self.sc.get(nm, np.ones(3))[None, :]
            m[:3, 3] = self.tr.get(nm, rig.local_rest(i))
            pa = rig.parent[i]
            M[i] = m if pa < 0 else M[pa] @ m
        return M

    def wpos(self, name):
        return self.fk()[self.rig.idx[name]][:3, 3]


class Sub:
    def __init__(self):
        self.V = []; self.F = []; self.J = []; self.W = []; self.C = []; self.n = 0


class Builder:
    def __init__(self, rig):
        self.rig = rig; self.subs = {}; self.mats = {}

    def mat(self, name, **inputs):
        ds = inputs.pop('double_sided', None); nd = inputs.pop('_node', {})
        self.mats[name] = dict(inputs=inputs, ds=ds, node=nd); self.subs[name] = Sub()

    # ---- weights helpers
    def jw(self, n, joint):
        J = np.zeros((n, 4), int); W = np.zeros((n, 4)); J[:, 0] = self.rig.idx[joint]; W[:, 0] = 1
        return J, W

    def auto(self, V, bones, power=4, k=4):
        """bones: list of joint names (segment joint->first child among list) or (joint,a,b)."""
        segs = []
        for b in bones:
            if isinstance(b, str):
                i = self.rig.idx[b]
                ch = [c for c in range(len(self.rig.names)) if self.rig.parent[c] == i]
                a = self.rig.pos[i]; e = self.rig.pos[ch[0]] if ch else a
                segs.append((i, a, e))
            else:
                segs.append((self.rig.idx[b[0]], np.array(b[1], float), np.array(b[2], float)))
        V = np.asarray(V, float)
        D = np.zeros((len(V), len(segs)))
        for s, (i, a, e) in enumerate(segs):
            ab = e - a; L2 = float(ab @ ab)
            tt = np.clip(((V - a) @ ab) / L2, 0, 1) if L2 > 1e-12 else np.zeros(len(V))
            D[:, s] = np.linalg.norm(V - (a + tt[:, None] * ab), axis=1)
        Wt = 1 / (D + 1e-3) ** power
        k = min(k, len(segs))
        order = np.argsort(-Wt, axis=1)[:, :k]
        J = np.zeros((len(V), 4), int); W = np.zeros((len(V), 4))
        for c in range(k):
            J[:, c] = [segs[s][0] for s in order[:, c]]
            W[:, c] = Wt[np.arange(len(V)), order[:, c]]
        W /= W.sum(1, keepdims=True)
        return J, W

    def _col(self, color, V, uv=None):
        if callable(color):
            c = np.asarray(color(V, uv), float)
            if c.ndim == 1: c = np.tile(c, (len(V), 1))
            return np.clip(c, 0, 1)
        return np.tile(np.asarray(color, float), (len(V), 1))

    def add(self, mat, V, F, J, W, color=(0.8, 0.8, 0.8), uv=None):
        s = self.subs[mat]
        V = np.asarray(V, float)
        s.V.append(V); s.F.append(np.asarray(F, int).reshape(-1, 3) + s.n)
        s.J.append(J); s.W.append(W); s.C.append(self._col(color, V, uv)); s.n += len(V)

    def _weights(self, V, w):
        if isinstance(w, str): return self.jw(len(V), w)
        if isinstance(w, (list,)): return self.auto(V, w)
        if isinstance(w, dict): return self.auto(V, w['bones'], w.get('power', 4), w.get('k', 4))
        return w

    # ---- primitives
    def tube(self, mat, ctrl, nseg=14, sub=4, color=(0.8, 0.8, 0.8), up=Z, cap=True, shape=None, weights=None, twist=0.0):
        """ctrl: list of (pos, r | (width,depth), joint). Radii blended smoothly, weights
        blended between consecutive ctrl joints."""
        P = np.array([c[0] for c in ctrl], float)
        R = np.array([(c[1], c[1]) if np.isscalar(c[1]) else c[1] for c in ctrl], float)
        jn = [self.rig.idx[c[2]] for c in ctrl]
        n = len(ctrl)

        def cr(A, i, f):
            a0 = A[max(i - 1, 0)]; a1 = A[i]; a2 = A[min(i + 1, n - 1)]; a3 = A[min(i + 2, n - 1)]
            return 0.5 * ((2 * a1) + (-a0 + a2) * f + (2 * a0 - 5 * a1 + 4 * a2 - a3) * f * f + (-a0 + 3 * a1 - 3 * a2 + a3) * f ** 3)
        rings = []
        for i in range(n - 1):
            for k in range(sub):
                rings.append((i, k / sub))
        rings.append((n - 2, 1.0))
        C = np.array([cr(P, i, f) for i, f in rings])
        RR = np.array([np.maximum(lerp(R[i], R[i + 1], smooth(f)), 1e-4) for i, f in rings])
        m = len(rings)
        T = np.zeros_like(C)
        T[1:-1] = C[2:] - C[:-2]; T[0] = C[1] - C[0]; T[-1] = C[-1] - C[-2]
        T = np.array([norm(t) for t in T])
        nrm = norm(np.asarray(up, float) - T[0] * np.dot(up, T[0]))
        if np.linalg.norm(nrm) < 1e-6: nrm = norm(np.cross(T[0], X))
        V = []; J = []; W = []; UV = []
        ang = np.arange(nseg) / nseg * TAU
        for r in range(m):
            nrm = norm(nrm - T[r] * np.dot(nrm, T[r]))
            b = np.cross(T[r], nrm)
            i, f = rings[r]
            tw = twist * r / (m - 1)
            for k in range(nseg):
                a = ang[k] + tw
                ca, sa = math.cos(a), math.sin(a)
                sc = shape(a, r / (m - 1)) if shape else 1.0
                V.append(C[r] + sc * (RR[r][1] * ca * nrm + RR[r][0] * sa * b))
                UV.append((k / nseg, r / (m - 1)))
            ff = smooth(f)
            jr = np.zeros(4, int); wr = np.zeros(4)
            jr[0] = jn[i]; jr[1] = jn[i + 1]; wr[0] = 1 - ff; wr[1] = ff
            if jr[0] == jr[1]: wr[:] = (1, 0, 0, 0)
            J += [jr] * nseg; W += [wr] * nseg
        F = []
        for r in range(m - 1):
            for k in range(nseg):
                a = r * nseg + k; b_ = r * nseg + (k + 1) % nseg; c = a + nseg; d = b_ + nseg
                F += [(a, b_, d), (a, d, c)]
        if cap:
            for end, r in ((0, 0), (1, m - 1)):
                ci = len(V); V.append(C[r]); UV.append((0.5, end))
                J.append(J[r * nseg]); W.append(W[r * nseg])
                for k in range(nseg):
                    a = r * nseg + k; b_ = r * nseg + (k + 1) % nseg
                    F.append((ci, b_, a) if end == 0 else (ci, a, b_))
        V = np.array(V); J = np.array(J); W = np.array(W)
        if weights is not None: J, W = self._weights(V, weights)
        self.add(mat, V, F, J, W, color, np.array(UV))
        return V

    def ball(self, mat, center, radii, weights, rot=None, seg=20, rings=12, color=(0.8, 0.8, 0.8), deform=None, power=None):
        """ellipsoid; power = superellipsoid exponent (<1 boxy)."""
        V = []; UV = []
        for r in range(rings + 1):
            th = math.pi * r / rings
            for k in range(seg):
                ph = TAU * k / seg
                V.append((math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph)))
                UV.append((k / seg, r / rings))
        V = np.array(V)
        if power is not None:
            V = np.sign(V) * np.abs(V) ** power
            V = V / np.max(np.abs(V), axis=1, keepdims=True) * (np.max(np.abs(V), axis=1, keepdims=True) ** 1.0)
        if deform: V = deform(V)
        V = V * np.asarray(radii, float) * np.ones(3)
        if rot is not None: V = V @ q2m(rot).T
        V = V + np.asarray(center, float)
        F = []
        for r in range(rings):
            for k in range(seg):
                a = r * seg + k; b_ = r * seg + (k + 1) % seg; c = a + seg; d = b_ + seg
                if r > 0: F.append((a, d, b_))
                if r < rings - 1: F.append((a, c, d))
        J, W = self._weights(V, weights)
        self.add(mat, V, F, J, W, color, np.array(UV))
        return V

    def box(self, mat, center, size, weights, rot=None, color=(0.8, 0.8, 0.8), bevel=0.12):
        """chamfered box, flat shaded (duplicated verts per face)."""
        hs = np.asarray(size, float) / 2
        bv = bevel * float(min(hs))
        pts = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    c = np.array([sx, sy, sz]) * hs
                    for ax in range(3):
                        p = c.copy()
                        for o in range(3):
                            if o != ax: p[o] -= np.sign(c[o]) * bv
                        pts.append(p)
        pts = np.array(pts)
        V = []; F = []

        def face(idx):
            ps = pts[idx]; c = ps.mean(0)
            nrm = norm(c) if np.linalg.norm(c) > 1e-9 else Z
            # sort around normal
            u = norm(ps[0] - c); w = np.cross(nrm, u)
            an = np.arctan2((ps - c) @ w, (ps - c) @ u); o = np.argsort(an)
            base = len(V)
            for i in o: V.append(ps[i])
            for i in range(1, len(o) - 1): F.append((base, base + i, base + i + 1))
        P = pts.reshape(2, 2, 2, 3, 3)
        ids = np.arange(24).reshape(2, 2, 2, 3)
        for ax in range(3):       # 6 big faces
            for s in (0, 1):
                sel = []
                for a in (0, 1):
                    for b_ in (0, 1):
                        ix = [0, 0, 0]; ix[ax] = s; o = [o_ for o_ in range(3) if o_ != ax]
                        ix[o[0]] = a; ix[o[1]] = b_
                        sel.append(ids[ix[0], ix[1], ix[2], ax])
                face(sel)
        for ax in range(3):       # 12 edge chamfers
            o = [o_ for o_ in range(3) if o_ != ax]
            for a in (0, 1):
                for b_ in (0, 1):
                    sel = []
                    for s in (0, 1):
                        ix = [0, 0, 0]; ix[ax] = s; ix[o[0]] = a; ix[o[1]] = b_
                        sel += [ids[ix[0], ix[1], ix[2], o[0]], ids[ix[0], ix[1], ix[2], o[1]]]
                    face(sel)
        for sx in (0, 1):         # 8 corners
            for sy in (0, 1):
                for sz in (0, 1):
                    face(list(ids[sx, sy, sz]))
        V = np.array(V)
        if rot is not None: V = V @ q2m(rot).T
        V = V + np.asarray(center, float)
        J, W = self._weights(V, weights)
        self.add(mat, V, F, J, W, color)

    def cyl(self, mat, a, b, r, weights, nseg=20, color=(0.8, 0.8, 0.8), r2=None):
        """sharp-capped cylinder/cone frustum from a to b."""
        a = np.asarray(a, float); b = np.asarray(b, float); r2 = r if r2 is None else r2
        t = norm(b - a); n0 = norm(np.cross(t, X) if abs(t[0]) < 0.9 else np.cross(t, Y)); b0 = np.cross(t, n0)
        V = []; F = []
        for k in range(nseg):
            an = TAU * k / nseg; d = math.cos(an) * n0 + math.sin(an) * b0
            V.append(a + r * d); V.append(b + r2 * d)
        for k in range(nseg):
            i0 = 2 * k; i1 = 2 * ((k + 1) % nseg)
            F += [(i0, i0 + 1, i1 + 1), (i0, i1 + 1, i1)]
        for end, c, rr in ((0, a, r), (1, b, r2)):
            base = len(V); V.append(c)
            for k in range(nseg):
                an = TAU * k / nseg; V.append(c + rr * (math.cos(an) * n0 + math.sin(an) * b0))
            for k in range(nseg):
                i0 = base + 1 + k; i1 = base + 1 + (k + 1) % nseg
                F.append((base, i0, i1) if end == 0 else (base, i1, i0))
        V = np.array(V)
        J, W = self._weights(V, weights)
        self.add(mat, V, F, J, W, color)

    def surf(self, mat, P, weights, color=(0.8, 0.8, 0.8)):
        """grid surface P[m][n][3]; weights: (J,W) arrays shaped (m*n,4) or joint/auto spec."""
        P = np.asarray(P, float); m, n = P.shape[:2]
        V = P.reshape(-1, 3); F = []
        for i in range(m - 1):
            for j in range(n - 1):
                a = i * n + j; b_ = a + 1; c = a + n; d = c + 1
                F += [(a, b_, d), (a, d, c)]
        UV = np.array([(j / (n - 1), i / (m - 1)) for i in range(m) for j in range(n)])
        J, W = self._weights(V, weights)
        self.add(mat, V, F, J, W, color, UV)

    # ---- export
    def mesh_nodes(self):
        rig = self.rig; out = []
        ibm = []
        for i in range(len(rig.names)):
            m = np.eye(4); m[:3, 3] = -rig.pos[i]
            ibm.append([round(float(x), 5) for x in m.T.reshape(-1)])
        jnames = [rig.prefix + n for n in rig.names]
        for name, s in self.subs.items():
            if not s.V: continue
            V = np.concatenate(s.V); F = np.concatenate(s.F); J = np.concatenate(s.J); W = np.concatenate(s.W); C = np.concatenate(s.C)
            N = np.zeros_like(V)
            fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            for c in range(3): np.add.at(N, F[:, c], fn)
            ln = np.linalg.norm(N, axis=1, keepdims=True); N = N / np.maximum(ln, 1e-12)
            md = self.mats[name]
            inputs = dict(md['inputs'])
            if inputs.pop('vcol', False): inputs['base_color'] = {"attribute": "COLOR_0"}
            if inputs.pop('vcol_sss', False): inputs['subsurface_color'] = {"attribute": "COLOR_0"}
            if inputs.pop('vcol_emit', False): inputs['emission_color'] = {"attribute": "COLOR_0"}
            attrs = {"POSITION": {"type": "vec3", "data": np.round(V, 4).tolist()},
                     "NORMAL": {"type": "vec3", "data": np.round(N, 3).tolist()},
                     "JOINTS_0": {"type": "uvec4", "data": J.astype(int).tolist()},
                     "WEIGHTS_0": {"type": "vec4", "data": np.round(W, 3).tolist()},
                     "COLOR_0": {"type": "vec3", "data": np.round(C, 3).tolist()}}
            mat = {"program": "std/openpbr", "inputs": inputs}
            if md['ds'] is not None: mat['double_sided'] = md['ds']
            out.append({**md['node'], "name": rig.prefix + "mesh_" + name, "type": "mesh",
                        "geometry": {"attributes": attrs, "indices": {"type": "u32", "data": F.reshape(-1).astype(int).tolist()}},
                        "materials": [mat],
                        "skin": {"joints": jnames, "inverse_bind_matrices": {"type": "mat4", "data": ibm}}})
        return out


def character_nodes(rig, builder, pose):
    """Return joint tracks and skinned mesh nodes for one character."""
    times = [round(frame / FPS, 6) for frame in range(KEY_COUNT)]
    # Close the loop with the same pose at t=0 and t=3.
    poses = [pose(frame / FPS) for frame in range(KEY_COUNT - 1)]
    poses.append(poses[0])
    names = rig.names
    nodes = {}
    for i, nm in enumerate(names):
        nd = {"name": rig.prefix + nm, "translation": [round(float(x), 5) for x in rig.local_rest(i)]}
        tracks = []
        rots = np.array([p.rot.get(nm, QI) for p in poses])
        for k in range(1, KEY_COUNT):
            if np.dot(rots[k], rots[k - 1]) < 0: rots[k] = -rots[k]
        if np.abs(rots - QI).max() > 1e-6:
            if np.abs(rots - rots[0]).max() > 1e-6:
                tracks.append({"path": ["rotation"], "keys": [[times[k], [round(float(x), 5) for x in rots[k]]] for k in range(KEY_COUNT)]})
            else:
                nd["rotation"] = [round(float(x), 5) for x in rots[0]]
        trs = np.array([p.tr.get(nm, rig.local_rest(i)) for p in poses])
        if np.abs(trs - trs[0]).max() > 1e-6:
            tracks.append({"path": ["translation"], "keys": [[times[k], [round(float(x), 5) for x in trs[k]]] for k in range(KEY_COUNT)]})
        else:
            nd["translation"] = [round(float(x), 5) for x in trs[0]]
        scs = np.array([p.sc.get(nm, np.ones(3)) for p in poses])
        if np.abs(scs - 1).max() > 1e-6:
            if np.abs(scs - scs[0]).max() > 1e-6:
                tracks.append({"path": ["scale"], "keys": [[times[k], [round(float(x), 5) for x in scs[k]]] for k in range(KEY_COUNT)]})
            else:
                nd["scale"] = [round(float(x), 5) for x in scs[0]]
        if tracks: nd["animation"] = [{"tracks": tracks}]
        nodes[i] = nd
    roots = []
    for i in range(len(names)):
        pa = rig.parent[i]
        if pa < 0: roots.append(nodes[i])
        else: nodes[pa].setdefault("children", []).append(nodes[i])
    return roots + builder.mesh_nodes()


def aim_q(ya, xhint):
    y = norm(ya); x = norm(np.asarray(xhint, float) - y * np.dot(xhint, y)); z = np.cross(x, y)
    return m2q(np.stack([x, y, z], axis=1))


def leg_ik(p, thigh, shin, hip, target, l1, l2, pole):
    knee, ank, pp = ik2(hip, target, l1, l2, pole)
    xh = np.cross(norm(hip - knee), pp)
    p.setw(thigh, aim_q(hip - knee, xh))
    p.setw(shin, aim_q(knee - ank, xh))
    return knee, ank


def kf(t, keys, period=DUR):
    """smooth-eased keyframes [(time, value)], cyclic over period."""
    t = t % period
    ks = sorted(keys)
    ks = [(ks[-1][0] - period, ks[-1][1])] + ks + [(ks[0][0] + period, ks[0][1])]
    for i in range(len(ks) - 1):
        if ks[i][0] <= t <= ks[i + 1][0]:
            f = (t - ks[i][0]) / max(ks[i + 1][0] - ks[i][0], 1e-9)
            return lerp(np.asarray(ks[i][1], float), np.asarray(ks[i + 1][1], float), smooth(f))
    return np.asarray(ks[0][1], float)
