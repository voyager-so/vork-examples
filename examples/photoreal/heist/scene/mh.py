"""MakeHuman (CC0 base mesh, rig, weights, targets; CC0/CC-BY clothes) loader, fitter and poser.

Reads the data files only (no MakeHuman code). Builds a shaped, clothed, posed human as plain triangle
meshes in metres, figure facing +Z, feet on y=0. Pose is given as aim directions and relative rotations per bone.
"""
import json
import math

import numpy as np

from paths import ASSETS as A
DM = 0.1  # MakeHuman units are decimetres


def load_obj(path):
    vs, vts, faces, groups, cur = [], [], [], [], ''
    for line in open(path, encoding='utf-8', errors='ignore'):
        if line.startswith('v '):
            vs.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('vt '):
            vts.append([float(x) for x in line.split()[1:3]])
        elif line.startswith('g '):
            cur = line.split()[1] if len(line.split()) > 1 else ''
        elif line.startswith('f '):
            corners = []
            for tok in line.split()[1:]:
                p = tok.split('/')
                corners.append((int(p[0]) - 1, int(p[1]) - 1 if len(p) > 1 and p[1] else -1))
            faces.append(corners); groups.append(cur)
    return np.array(vs, float), np.array(vts, float) if vts else np.zeros((1, 2)), faces, groups


def load_target(path):
    d = np.loadtxt(path, comments='#')
    return d[:, 0].astype(int), d[:, 1:4]


def load_mhclo(path):
    info = {'scale': {}, 'refs': [], 'delete': []}
    mode = None
    for line in open(path, encoding='utf-8', errors='ignore'):
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        tok = s.split()
        if tok[0] in ('x_scale', 'y_scale', 'z_scale'):
            info['scale'][tok[0][0]] = (int(tok[1]), int(tok[2]), float(tok[3])); continue
        if tok[0] == 'obj_file':
            info['obj'] = tok[1]; continue
        if tok[0] == 'verts':
            mode = 'verts'; continue
        if tok[0] == 'delete_verts':
            mode = 'delete'; continue
        if tok[0] in ('material', 'name', 'uuid', 'tag', 'basemesh', 'z_depth', 'max_pole', 'vertexboneweights_file', 'special_suffix'):
            continue
        if mode == 'verts':
            if len(tok) == 9:
                info['refs'].append([int(tok[0]), int(tok[1]), int(tok[2]), float(tok[3]), float(tok[4]), float(tok[5]), float(tok[6]), float(tok[7]), float(tok[8])])
            elif len(tok) == 1:
                v = int(tok[0]); info['refs'].append([v, v, v, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        elif mode == 'delete':
            i = 0
            while i < len(tok):
                if i + 2 < len(tok) and tok[i + 1] == '-':
                    info['delete'] += list(range(int(tok[i]), int(tok[i + 2]) + 1)); i += 3
                else:
                    info['delete'].append(int(tok[i])); i += 1
    info['refs'] = np.array(info['refs'], float)
    return info


class Base:
    """Base mesh, skeleton and weights, loaded once."""
    def __init__(self):
        self.v, self.vt, self.faces, self.groups = load_obj(A / 'mh_base/base.obj')
        sk = json.load(open(A / 'mh_base/default.mhskel'))
        self.bones = sk['bones']; self.joints = sk['joints']
        w = json.load(open(A / 'mh_base/default_weights.mhw'))['weights']
        self.names = list(self.bones)
        self.bidx = {n: i for i, n in enumerate(self.names)}
        nv = len(self.v)
        # sparse weights: dense is 19158 x 163 floats = fine
        W = np.zeros((nv, len(self.names)), np.float32)
        for b, lst in w.items():
            if b not in self.bidx: continue
            arr = np.array(lst)
            W[arr[:, 0].astype(int), self.bidx[b]] = arr[:, 1]
        s = W.sum(1, keepdims=True); s[s == 0] = 1
        self.W = W / s
        # hierarchy order
        order, seen = [], set()
        def visit(n):
            if n in seen: return
            p = self.bones[n]['parent']
            if p: visit(p)
            seen.add(n); order.append(n)
        for n in self.names: visit(n)
        self.order = order
        self.targets = {}
        bv = sorted({v for f, g in zip(self.faces, self.groups) if g == 'body' for v, _ in f})
        self.body_ix = np.array(bv)

    def target(self, name):
        if name not in self.targets:
            self.targets[name] = load_target(A / 'mh_base' / f'{name}.target')
        return self.targets[name]


_BASE = None
def base():
    global _BASE
    if _BASE is None: _BASE = Base()
    return _BASE


def qrot(axis, ang):
    axis = np.asarray(axis, float); axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def from_to(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    c = np.cross(a, b); d = float(np.dot(a, b))
    if d > 0.999999: return np.eye(3)
    if d < -0.999999:
        ax = np.cross(a, [1, 0, 0])
        if np.linalg.norm(ax) < 1e-6: ax = np.cross(a, [0, 0, 1])
        return qrot(ax, math.pi)
    return qrot(c, math.atan2(np.linalg.norm(c), d))


def build(shape, clothes, pose, hide_body=False):
    """shape: {target_name: weight}. clothes: list of (asset_folder, mhclo_file). pose: {bone: spec}.
    spec keys: 'aim': world dir for head->tail, 'rot': (axis, degrees) applied in world after parent, 'twist': degrees about bone.
    Returns list of parts: dict(name, P, N, UV, I) in metres, plus the posed joint dict."""
    B = base()
    V = B.v.copy()
    for t, w in shape.items():
        idx, d = B.target(t)
        V[idx] += w * d
    # joints from vertex means
    J = {k: V[np.array(ix)].mean(0) for k, ix in B.joints.items()}
    head = {n: J[B.bones[n]['head']] for n in B.names}
    tail = {n: J[B.bones[n]['tail']] for n in B.names}
    # forward kinematics
    R, T = {}, {}
    for n in B.order:
        p = B.bones[n]['parent']
        Rp = R[p] if p else np.eye(3)
        Tp = (lambda x, p=p: (R[p] @ (x - head[p]) + T[p])) if p else (lambda x: x)
        ph = Tp(head[n])
        Rb = Rp
        spec = pose.get(n, {})
        if 'rot' in spec:
            for ax, deg in (spec['rot'] if isinstance(spec['rot'][0][0], (list, tuple)) else [spec['rot']]):
                Rb = qrot(ax, math.radians(deg)) @ Rb
        if 'aim' in spec:
            cur = Rb @ (tail[n] - head[n])
            Rb = from_to(cur, np.asarray(spec['aim'], float)) @ Rb
        if 'curl' in spec:
            deg, palm = spec['curl']
            ax = np.cross(tail[n] - head[n], np.asarray(palm, float))
            Rb = Rb @ qrot(ax, math.radians(deg))
        if 'twist' in spec:
            ax = Rb @ (tail[n] - head[n])
            Rb = qrot(ax, math.radians(spec['twist'])) @ Rb
        R[n] = Rb; T[n] = ph
    names = B.names
    Rs = np.stack([R[n] for n in names]); Ts = np.stack([T[n] for n in names]); Hs = np.stack([head[n] for n in names])

    def skin(P, Wt):
        # P: (k,3) rest, Wt: (k,nb)
        out = np.zeros_like(P)
        nz = np.nonzero(np.abs(Wt).sum(0) > 0)[0]
        for b in nz:
            w = Wt[:, b]
            m = w != 0
            out[m] += w[m, None] * ((P[m] - Hs[b]) @ Rs[b].T + Ts[b])
        return out

    parts = []
    deleted = set()
    fitted = []
    for item in clothes:
        folder, fn = item[0], item[1]
        opts = item[2] if len(item) > 2 else {}
        c = load_mhclo(A / folder / fn)
        deleted.update(c['delete'])
        cv, cvt, cf, _ = load_obj(A / folder / c['obj'])
        r = c['refs']
        i0, i1, i2 = r[:, 0].astype(int), r[:, 1].astype(int), r[:, 2].astype(int)
        sc = np.ones(3)
        for k, ax in (('x', 0), ('y', 1), ('z', 2)):
            if k in c['scale']:
                a, b_, dist = c['scale'][k]
                sc[ax] = abs(V[a][ax] - V[b_][ax]) / dist
        P = V[i0] * r[:, 3:4] + V[i1] * r[:, 4:5] + V[i2] * r[:, 5:6] + r[:, 6:9] * sc
        # weights from the nearest body vertices (inverse distance, k=4): the reference triangles carry
        # negative barycentrics that extrapolate weights and tear cloth at elbows and armpits
        Wt = np.zeros((len(P), B.W.shape[1]), np.float32)
        body_ix = B.body_ix
        Vb = V[body_ix]
        for s0 in range(0, len(P), 2048):
            q = P[s0:s0 + 2048]
            d2 = ((q[:, None, :] - Vb[None, :, :]) ** 2).sum(2)
            nn = np.argpartition(d2, 4, axis=1)[:, :4]
            dn = np.sqrt(np.take_along_axis(d2, nn, 1)) + 1e-4
            wn = 1.0 / dn; wn /= wn.sum(1, keepdims=True)
            Wt[s0:s0 + 2048] = (B.W[body_ix[nn]] * wn[:, :, None]).sum(1)
        if not opts.get('hand', False):
            # garments other than gloves follow the wrist, not the fingers (curled fingers drag sleeve cuffs)
            for side in ('L', 'R'):
                wi = B.bidx[f'wrist.{side}']
                for n in B.names:
                    if n.endswith('.' + side) and (n.startswith('finger') or n.startswith('metacarpal')):
                        bi = B.bidx[n]; Wt[:, wi] += Wt[:, bi]; Wt[:, bi] = 0
        if opts.get('wrinkle', 0) > 0:
            P = P + vnormals(P, cf) * (opts['wrinkle'] / DM) * fold_noise(P, opts.get('seed', 0))[:, None]
        if 'eyeslot' in opts:
            hw, hh, fwd = opts['eyeslot']
            el, er = J['eye.L____head'], J['eye.R____head']
            ec = (el + er) / 2
            def inside(f):
                p = P[[v_ for v_, _ in f]].mean(0)
                return abs(p[0] - ec[0]) < hw and abs(p[1] - ec[1]) < hh and p[2] > ec[2] - fwd
            cf = [f for f in cf if not inside(f)]
        if not opts.get('keep_body', True):
            pass
        fitted.append((opts.get('name', folder), skin(P, Wt), cvt, cf))
    if not hide_body:
        keep = [k for k, (f, g) in enumerate(zip(B.faces, B.groups)) if g == 'body' and not any(v in deleted for v, _ in f)]
        bodyP = skin(V, B.W)
        parts.append(mesh_part('body', bodyP, B.vt, [B.faces[k] for k in keep]))
    for folder, P, vt, f in fitted:
        parts.append(mesh_part(folder, P, vt, f))
    # ground: lowest point to y=0, metres
    ymin = min(p['P'][:, 1].min() for p in parts)
    for p in parts:
        p['P'] = (p['P'] - [0, ymin, 0]) * DM
    joints = {n: (T[n] - [0, ymin, 0]) * DM for n in names}
    return parts, joints


def vnormals(P, faces):
    N = np.zeros_like(P)
    for f in faces:
        idx = [v for v, _ in f]
        for k in range(1, len(idx) - 1):
            a, b, c = P[idx[0]], P[idx[k]], P[idx[k + 1]]
            n = np.cross(b - a, c - a)
            N[idx[0]] += n; N[idx[k]] += n; N[idx[k + 1]] += n
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def fold_noise(P, seed):
    """Cloth folds: bands mostly across the vertical (limb) axis, broken up by a low-frequency field. P in dm."""
    r = np.random.default_rng(1234 + seed)
    f = np.zeros(len(P))
    for k in range(10):
        d = np.array([r.normal(0, 0.35), 1.0, r.normal(0, 0.35)]); d /= np.linalg.norm(d)
        fr = r.uniform(9.0, 18.0)   # radians per dm: 3.5-7 cm wavelength
        f += np.sin(P @ d * fr + r.uniform(0, 6.28)) * r.uniform(0.5, 1.0)
    low = np.zeros(len(P))
    for k in range(4):
        d = r.normal(size=3); d /= np.linalg.norm(d)
        low += np.sin(P @ d * r.uniform(1.5, 3.0) + r.uniform(0, 6.28))
    f = f / 4.0 * np.clip(0.5 + 0.35 * low, 0, 1)
    return np.tanh(f * 1.5)


def mesh_part(name, P, vt, faces):
    # smooth normals on positions
    tris = []
    for f in faces:
        for k in range(1, len(f) - 1):
            tris.append((f[0], f[k], f[k + 1]))
    tri_v = np.array([[c[0] for c in t] for t in tris])
    tri_t = np.array([[c[1] for c in t] for t in tris])
    a, b, c = P[tri_v[:, 0]], P[tri_v[:, 1]], P[tri_v[:, 2]]
    fn = np.cross(b - a, c - a)
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, tri_v[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    # unique (v, vt) corners
    key = tri_v.astype(np.int64) * (len(vt) + 1) + (tri_t.astype(np.int64) + 1)
    uk, inv = np.unique(key.ravel(), return_inverse=True)
    vi = uk // (len(vt) + 1); ti = uk % (len(vt) + 1) - 1
    UV = np.where(ti[:, None] >= 0, vt[np.maximum(ti, 0)], 0.0)
    UV = np.stack([UV[:, 0], 1.0 - UV[:, 1]], 1)  # obj v up -> image v down
    return {'name': name, 'P': P[vi], 'N': N[vi], 'UV': UV, 'I': inv.reshape(-1).astype(np.uint32)}
