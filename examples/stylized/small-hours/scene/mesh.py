"""Small mesh builder: flat-shaded quads/boxes with per-vertex attributes, packed into one binary file."""
import numpy as np


class Mesh:
    def __init__(self, attrs):
        # attrs: {name: width} for per-vertex custom attributes (COLOR_0 is width 3)
        self.spec = dict(attrs)
        self.P, self.N, self.I = [], [], []
        self.A = {k: [] for k in attrs}
        self.n = 0
        self.centre = None   # when set, quads and triangles are wound to face away from it

    def _push(self, pts, nrm, tris, vals):
        pts = np.asarray(pts, np.float32)
        k = len(pts)
        self.P.append(pts)
        self.N.append(np.broadcast_to(np.asarray(nrm, np.float32), (k, 3)) if np.ndim(nrm) == 1 else np.asarray(nrm, np.float32))
        self.I.append(np.asarray(tris, np.uint32) + self.n)
        for name, w in self.spec.items():
            v = np.asarray(vals[name], np.float32).reshape(-1)
            if v.size == w:
                v = np.broadcast_to(v, (k, w))
            else:
                v = v.reshape(k, w)
            self.A[name].append(v)
        self.n += k

    def quad(self, a, b, c, d, **vals):
        """a,b,c,d counter-clockwise seen from the front."""
        a, b, c, d = (np.asarray(x, np.float64) for x in (a, b, c, d))
        n = np.cross(b - a, d - a)
        ln = np.linalg.norm(n)
        if ln == 0:
            return
        if self.centre is not None and np.dot(n, (a + b + c + d) / 4 - self.centre) < 0:
            a, b, c, d, n = d, c, b, a, -n
        self._push([a, b, c, d], n / ln, [[0, 1, 2], [0, 2, 3]], vals)

    def tri(self, a, b, c, **vals):
        a, b, c = (np.asarray(x, np.float64) for x in (a, b, c))
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln == 0:
            return
        if self.centre is not None and np.dot(n, (a + b + c) / 3 - self.centre) < 0:
            a, b, c, n = c, b, a, -n
        self._push([a, b, c], n / ln, [[0, 1, 2]], vals)

    def box(self, lo, hi, frame=None, bottom=False, **vals):
        """Axis box lo..hi in a local frame (origin, ex, ey, ez) mapped to world."""
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        if frame is not None:
            o, ex, ey, ez = frame
            c = [o + ex * p[0] + ey * p[1] + ez * p[2] for p in c]
        c = [np.asarray(p, np.float64) for p in c]
        faces = [(4, 5, 6, 7), (1, 0, 3, 2), (0, 4, 7, 3), (5, 1, 2, 6), (3, 7, 6, 2)]
        if bottom:
            faces.append((0, 1, 5, 4))
        keep = self.centre
        self.centre = sum(c) / 8.0          # a box is convex: wind every face away from its own centre
        for f in faces:
            self.quad(*(c[i] for i in f), **vals)
        self.centre = keep

    def quad_n(self, a, b, c, d, nrm, **vals):
        """Quad wound so its normal points along nrm."""
        a, b, c, d = (np.asarray(x, np.float64) for x in (a, b, c, d))
        n = np.cross(b - a, d - a)
        ln = np.linalg.norm(n)
        if ln == 0:
            return
        if np.dot(n, nrm) < 0:
            a, b, c, d, n = d, c, b, a, -n
            vals = {k: (np.asarray(v).reshape(4, -1)[::-1] if np.asarray(v).size == 4 * self.spec[k] and self.spec[k] > 0 and np.asarray(v).size != self.spec[k] else v)
                    for k, v in vals.items()}
        self._push([a, b, c, d], n / ln, [[0, 1, 2], [0, 2, 3]], vals)

    def tri_n(self, a, b, c, nrm, **vals):
        a, b, c = (np.asarray(x, np.float64) for x in (a, b, c))
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln == 0:
            return
        if np.dot(n, nrm) < 0:
            a, b, c, n = c, b, a, -n
        self._push([a, b, c], n / ln, [[0, 1, 2]], vals)

    def cylinder(self, base, axis, r, h, seg=8, cap=True, r_top=None, **vals):
        """Smooth-shaded cylinder (or frustum) from base along unit axis."""
        base = np.asarray(base, np.float64); axis = np.asarray(axis, np.float64)
        axis = axis / np.linalg.norm(axis)
        tmp = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 0, 1.0])
        u = np.cross(axis, tmp); u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        rt = r if r_top is None else r_top
        ang = np.linspace(0, 2 * np.pi, seg + 1)[:-1]
        d = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v
        lo = base + d * r
        hi = base + axis * h + d * rt
        P = np.concatenate([lo, hi])
        N = np.concatenate([d, d])
        I = []
        for i in range(seg):
            j = (i + 1) % seg
            I += [[i, j, seg + j], [i, seg + j, seg + i]]
        self._push(P, N, I, vals)
        if cap:
            top = base + axis * h
            ring = [hi[i] for i in range(seg)]
            for i in range(seg):
                self.tri_n(top, ring[i], ring[(i + 1) % seg], axis, **vals)

    def add_indexed(self, pts, nrm, tris, **vals):
        self._push(pts, nrm, tris, vals)

    def arrays(self):
        out = {"POSITION": np.concatenate(self.P), "NORMAL": np.concatenate(self.N)}
        for k in self.spec:
            out[k] = np.concatenate(self.A[k])
        return out, np.concatenate(self.I).reshape(-1)


class Packer:
    """Collects typed buffers into one little-endian file with scene buffer entries."""

    def __init__(self, filename):
        self.filename = filename
        self.chunks = []
        self.off = 0
        self.buffers = {}

    def add(self, name, arr, typ):
        arr = np.ascontiguousarray(arr, np.uint32 if typ == "u32" else np.float32)
        b = arr.tobytes()
        cnt = {"f32": arr.size, "u32": arr.size, "vec2": arr.size // 2, "vec3": arr.size // 3, "vec4": arr.size // 4}[typ]
        self.buffers[name] = {"type": typ, "file": self.filename, "offset": self.off, "count": int(cnt)}
        self.chunks.append(b)
        self.off += len(b)
        pad = (-self.off) % 4
        if pad:
            self.chunks.append(b"\0" * pad)
            self.off += pad
        return name

    def mesh(self, name, mesh, types=None):
        arrs, idx = mesh.arrays()
        attrs = {}
        for k, a in arrs.items():
            w = a.shape[1] if a.ndim == 2 else 1
            typ = {1: "f32", 2: "vec2", 3: "vec3", 4: "vec4"}[w]
            attrs[k] = self.add(f"{name}_{k}", a, typ)
        ind = self.add(f"{name}_idx", idx, "u32")
        return {"attributes": attrs, "indices": ind}, len(idx) // 3

    def write(self, path):
        with open(path, "wb") as f:
            for c in self.chunks:
                f.write(c)


def icosphere(level):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7),
         (9, 8, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(level):
        cache = {}
        nf = []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = v[a] + v[b]
                v.append(m / np.linalg.norm(m))
                cache[key] = len(v) - 1
            return cache[key]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(v), np.array(f, np.uint32)
