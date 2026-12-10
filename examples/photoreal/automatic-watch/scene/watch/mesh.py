"""Triangle mesh construction for machined parts.

Parts are built the way they are machined: flat stock cut to an outline
(`prism`, with chamfered edges for the anglage), turned parts (`revolve`) and
drawn strip (`ribbon`). Every face is tagged with a *finish* name so that the
top of a bridge, its polished bevel and its grained flank become separate
materials. Units are millimetres; `Mesh.groups` maps finish -> arrays.
"""
import numpy as np
import mapbox_earcut as earcut
import shapely
from shapely.geometry import Polygon, MultiPolygon

TAU = 2 * np.pi


class Mesh:
    def __init__(self):
        self.groups = {}      # finish -> [positions list, normals list, index list, vertex count]

    def add(self, finish, positions, normals, triangles):
        positions = np.asarray(positions, np.float64).reshape(-1, 3)
        normals = np.asarray(normals, np.float64).reshape(-1, 3)
        triangles = np.asarray(triangles, np.int64).reshape(-1, 3)
        if len(triangles) == 0:
            return
        g = self.groups.setdefault(finish, [[], [], [], 0])
        g[0].append(positions)
        g[1].append(normals)
        g[2].append(triangles + g[3])
        g[3] += len(positions)

    def merge(self, other, matrix=None, rename=None):
        for finish, (p, n, t) in other.arrays().items():
            if matrix is not None:
                p = p @ matrix[:3, :3].T + matrix[:3, 3]
                n = n @ matrix[:3, :3].T
            self.add(rename.get(finish, finish) if rename else finish, p, n, t)
        return self

    def arrays(self):
        out = {}
        for finish, (p, n, t, _) in self.groups.items():
            nn = np.concatenate(n)
            nn = nn / np.maximum(np.linalg.norm(nn, axis=1), 1e-12)[:, None]
            out[finish] = (np.concatenate(p), nn, np.concatenate(t))
        return out

    def transformed(self, matrix):
        return Mesh().merge(self, matrix)

    def triangle_count(self):
        return sum(len(np.concatenate(g[2])) for g in self.groups.values())

    def bounds(self):
        pts = np.concatenate([np.concatenate(g[0]) for g in self.groups.values()])
        return pts.min(0), pts.max(0)


def translation(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def rotation_z(angle):
    m = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    m[:2, :2] = [[c, -s], [s, c]]
    return m


def rotation_x(angle):
    m = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    m[1:3, 1:3] = [[c, -s], [s, c]]
    return m


def rotation_y(angle):
    m = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


# ---------------------------------------------------------------- 2D helpers

def polygons_of(shape):
    if shape.is_empty:
        return []
    if isinstance(shape, Polygon):
        return [shape]
    if isinstance(shape, MultiPolygon):
        return list(shape.geoms)
    return [g for g in shape.geoms if isinstance(g, Polygon)]


def disc(x, y, r, n=96):
    a = np.arange(n) * TAU / n
    return Polygon(np.stack([x + r * np.cos(a), y + r * np.sin(a)], -1))


def ring_points(ring, min_edge=1e-5):
    pts = np.asarray(ring.coords)[:-1]
    keep = np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1) > min_edge
    return pts[keep]


def fillet(shape, convex=0.0, concave=0.0, resolution=10):
    """Round convex corners by `convex` and concave ones by `concave` (mm)."""
    if concave > 0:
        shape = shape.buffer(concave, resolution).buffer(-concave, resolution)
    if convex > 0:
        shape = shape.buffer(-convex, resolution).buffer(convex, resolution)
    return shape


def _ring_frames(pts, sharp_deg=32.0):
    """Edge normals (away from material) and per-vertex miter vectors of a closed ring."""
    nxt = np.roll(pts, -1, axis=0)
    e = nxt - pts
    ln = np.linalg.norm(e, axis=1)
    en = np.stack([e[:, 1], -e[:, 0]], -1) / ln[:, None]         # normal of edge i (pts[i]->pts[i+1])
    prev = np.roll(en, 1, axis=0)                                # edge ending at vertex i
    dot = np.clip(np.sum(prev * en, axis=1), -1, 1)
    miter = (prev + en) / np.maximum(1 + dot, 0.35)[:, None]
    sharp = dot < np.cos(np.radians(sharp_deg))
    return en, prev, miter, sharp


def _offset_ring(pts, amount):
    """Move a ring into the material by `amount` (vertex-wise miter offset)."""
    _, _, miter, _ = _ring_frames(pts)
    return pts - amount * miter


def _triangulate(rings):
    verts = np.concatenate(rings)
    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    tris = earcut.triangulate_float64(verts, ends).reshape(-1, 3)
    return verts, tris


def _band(mesh, finish, lower, upper, z_lower, z_upper, sharp_deg=32.0, flat_normal_z=None):
    """Quad strip between two corresponding rings (lower at z_lower, upper at z_upper).

    Normals are smooth along the ring except at corners sharper than sharp_deg.
    """
    n = len(lower)
    en, prev, miter, sharp = _ring_frames(lower, sharp_deg)
    # slope of the band: for a chamfer the normal tilts toward +z or -z
    dz = z_upper - z_lower
    run = np.mean(np.linalg.norm(upper - lower, axis=1))
    # outward in-plane normal scaled, plus vertical component from the slope
    if run < 1e-9:
        nz_scale, nxy_scale = 0.0, 1.0
    else:
        # band surface direction (run inward, dz up) -> normal = (dz * n_out, run) normalised
        nxy_scale, nz_scale = abs(dz), run * np.sign(dz) if flat_normal_z is None else flat_normal_z
        norm = np.hypot(nxy_scale, nz_scale)
        nxy_scale, nz_scale = nxy_scale / norm, nz_scale / norm
    P, N, T = [], [], []
    idx = 0
    for i in range(n):
        j = (i + 1) % n
        # vertex normals at i (as start of edge i) and j (as end of edge i)
        def vn(k, edge_normal):
            if sharp[k]:
                v = edge_normal
            else:
                v = miter[k] / max(np.linalg.norm(miter[k]), 1e-9)
            return np.array([v[0] * nxy_scale, v[1] * nxy_scale, nz_scale])
        ni, nj = vn(i, en[i]), vn(j, en[i])
        P += [[*lower[i], z_lower], [*lower[j], z_lower], [*upper[j], z_upper], [*upper[i], z_upper]]
        N += [ni, nj, nj, ni]
        if dz >= 0:
            T += [[idx, idx + 1, idx + 2], [idx, idx + 2, idx + 3]]
        else:
            T += [[idx, idx + 2, idx + 1], [idx, idx + 3, idx + 2]]
        idx += 4
    mesh.add(finish, P, N, T)


def prism(mesh, shape, z0, z1, finishes, chamfer_top=0.0, chamfer_bottom=0.0,
          hole_chamfer_top=None, hole_chamfer_bottom=None, hole_finishes=None, sharp_deg=32.0,
          cap_top=True, cap_bottom=True, top_cut=None):
    """Extrude a shapely shape from z0 to z1 with 45-degree chamfers.

    finishes: dict with keys top, bottom, wall, chamfer (missing keys fall back to wall/top).
    hole_chamfer_*: chamfer for interior rings (countersinks); defaults to the outer value.
    hole_finishes: optional dict (wall, chamfer) for interior rings.
    """
    f_top = finishes.get('top', 'default')
    f_bot = finishes.get('bottom', f_top)
    f_wall = finishes.get('wall', f_top)
    f_cham = finishes.get('chamfer', f_wall)
    hf = hole_finishes or {}
    h_wall = hf.get('wall', f_wall)
    h_cham = hf.get('chamfer', f_cham)
    if hole_chamfer_top is None:
        hole_chamfer_top = chamfer_top
    if hole_chamfer_bottom is None:
        hole_chamfer_bottom = chamfer_bottom
    for poly in polygons_of(shape):
        poly = shapely.geometry.polygon.orient(poly, 1.0)
        rings = [ring_points(poly.exterior)] + [ring_points(r) for r in poly.interiors]
        top_rings, bot_rings = [], []
        for k, pts in enumerate(rings):
            if len(pts) < 3:
                continue
            ct = chamfer_top if k == 0 else hole_chamfer_top
            cb = chamfer_bottom if k == 0 else hole_chamfer_bottom
            wall = f_wall if k == 0 else h_wall
            cham = f_cham if k == 0 else h_cham
            top = _offset_ring(pts, ct) if ct > 0 else pts
            bot = _offset_ring(pts, cb) if cb > 0 else pts
            _band(mesh, wall, pts, pts, z0 + cb, z1 - ct, sharp_deg)
            if ct > 0:
                _band(mesh, cham, pts, top, z1 - ct, z1, sharp_deg)
            if cb > 0:
                _band(mesh, cham, pts, bot, z0 + cb, z0, sharp_deg)
            top_rings.append(top)
            bot_rings.append(bot)
        if cap_top and top_rings:
            cap_sets = [top_rings]
            if top_cut is not None:
                # leave an opening in the top face (for engraving pockets)
                face = Polygon(top_rings[0], top_rings[1:]).buffer(0).difference(top_cut)
                cap_sets = [[ring_points(q.exterior)] + [ring_points(r) for r in q.interiors]
                            for q in polygons_of(face)]
            for rings_ in cap_sets:
                v, t = _triangulate(rings_)
                mesh.add(f_top, np.column_stack([v, np.full(len(v), z1)]), np.tile([0, 0, 1.0], (len(v), 1)), t)
        if cap_bottom and bot_rings:
            v, t = _triangulate(bot_rings)
            mesh.add(f_bot, np.column_stack([v, np.full(len(v), z0)]), np.tile([0, 0, -1.0], (len(v), 1)), t[:, ::-1])
    return mesh


def revolve(mesh, profile, finish, segments=96, centre=(0.0, 0.0), smooth_deg=28.0):
    """Lathe a profile of (r, z) points about the z axis through `centre`.

    profile: list of (r, z) or (r, z, finish) -- the finish applies to the segment
    that *starts* at that point. Walk the profile so the material is on the left
    (bottom axis -> outside -> top axis gives outward normals).
    Corners sharper than smooth_deg are split.
    """
    pts = [(p[0], p[1]) for p in profile]
    fins = [p[2] if len(p) > 2 else finish for p in profile]
    pts = np.array(pts, float)
    seg = pts[1:] - pts[:-1]
    ln = np.linalg.norm(seg, axis=1)
    ok = ln > 1e-9
    # segment normals in the (r, z) half-plane: rotate direction clockwise
    sn = np.zeros_like(seg)
    sn[ok] = np.stack([seg[ok, 1], -seg[ok, 0]], -1) / ln[ok, None]
    a = np.arange(segments + 1) * TAU / segments
    ca, sa = np.cos(a), np.sin(a)
    ca[-1], sa[-1] = ca[0], sa[0]          # close the seam exactly, so solids weld shut
    cos_lim = np.cos(np.radians(smooth_deg))
    for i in range(len(seg)):
        if not ok[i]:
            continue
        n0 = sn[i].copy()
        n1 = sn[i].copy()
        if i > 0 and ok[i - 1] and np.dot(sn[i - 1], sn[i]) > cos_lim and fins[i - 1] == fins[i]:
            n0 = sn[i - 1] + sn[i]
        if i + 1 < len(seg) and ok[i + 1] and np.dot(sn[i + 1], sn[i]) > cos_lim and fins[i + 1] == fins[i]:
            n1 = sn[i + 1] + sn[i]
        n0 /= np.linalg.norm(n0)
        n1 /= np.linalg.norm(n1)
        (r0, z0), (r1, z1) = pts[i], pts[i + 1]
        P = np.concatenate([
            np.stack([centre[0] + r0 * ca, centre[1] + r0 * sa, np.full_like(a, z0)], -1),
            np.stack([centre[0] + r1 * ca, centre[1] + r1 * sa, np.full_like(a, z1)], -1)])
        N = np.concatenate([
            np.stack([n0[0] * ca, n0[0] * sa, np.full_like(a, n0[1])], -1),
            np.stack([n1[0] * ca, n1[0] * sa, np.full_like(a, n1[1])], -1)])
        k = np.arange(segments)
        m = segments + 1
        T = []
        if r0 > 1e-9:
            T.append(np.stack([k, k + 1, m + k], -1))
        if r1 > 1e-9:
            T.append(np.stack([k + 1, m + k + 1, m + k], -1))
        mesh.add(fins[i], P, N, np.concatenate(T))
    return mesh


def arc_profile(cr, cz, radius, a0, a1, n=8):
    """Points on a circle in the (r, z) half-plane, for rounded lathe profiles."""
    a = np.linspace(a0, a1, n)
    return [(cr + radius * np.cos(t), cz + radius * np.sin(t)) for t in a]


def ribbon(mesh, centreline, thickness, z0, z1, finish, edge_finish=None, closed=False, caps=True, bevel=0.0):
    """Rectangular strip following a 2D centreline: `thickness` in-plane, z0..z1 tall.

    bevel > 0 breaks the four long edges, as on rolled spring strip. Faces are separate so
    the edges stay sharp. Returns, per finish, the station index of every vertex (used to
    attach deformation data).
    """
    c = np.asarray(centreline, float)
    n = len(c)
    if closed:
        d = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
    else:
        d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    left = np.stack([-d[:, 1], d[:, 0]], -1)
    edge_finish = edge_finish or finish
    h, b = thickness / 2, bevel
    if b > 0:
        section = [(-h, z0 + b), (-h, z1 - b), (-h + b, z1), (h - b, z1), (h, z1 - b), (h, z0 + b), (h - b, z0), (-h + b, z0)]
        kinds = [finish, edge_finish, edge_finish, edge_finish, finish, edge_finish, edge_finish, edge_finish]
    else:
        section = [(-h, z0), (-h, z1), (h, z1), (h, z0)]
        kinds = [finish, edge_finish, finish, edge_finish]
    stations = {}
    m = len(section)
    for i in range(m):
        (la, za), (lb, zb) = section[i], section[(i + 1) % m]
        dl, dz = lb - la, zb - za
        ln = np.hypot(dl, dz)
        nl, nz = -dz / ln, dl / ln
        ring_a = np.column_stack([c + left * la, np.full(n, za)])
        ring_b = np.column_stack([c + left * lb, np.full(n, zb)])
        normal = np.column_stack([left * nl, np.full(n, nz)])
        P = np.concatenate([ring_a, ring_b])
        N = np.concatenate([normal, normal])
        k = np.arange(n if closed else n - 1)
        k1 = (k + 1) % n
        T = np.concatenate([np.stack([k, k1, n + k1], -1), np.stack([k, n + k1, n + k], -1)])
        mesh.add(kinds[i], P, N, T)
        stations.setdefault(kinds[i], []).append(np.concatenate([np.arange(n), np.arange(n)]))
    if caps and not closed:
        for end, sgn in ((0, -1.0), (n - 1, 1.0)):
            P = [[*(c[end] + left[end] * l), z] for l, z in section]
            N = np.tile([*(sgn * d[end]), 0.0], (m, 1))
            fan = [[0, i, i + 1] for i in range(1, m - 1)]
            T = fan if sgn < 0 else [[a, cc, bb] for a, bb, cc in fan]
            mesh.add(edge_finish, P, N, T)
            stations.setdefault(edge_finish, []).append(np.full(m, end))
    return {k: np.concatenate(v) for k, v in stations.items()}


def from_manifold(mesh, manifold, classify, sharp_deg=30.0):
    """Add a manifold3d solid, splitting faces into finishes with classify(centroid, normal)."""
    m = manifold.to_mesh()
    verts = np.asarray(m.vert_properties)[:, :3].astype(float)
    tris = np.asarray(m.tri_verts).astype(np.int64)
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    area = np.linalg.norm(fn, axis=1)
    good = area > 1e-14
    tris, fn, area = tris[good], fn[good], area[good]
    fnu = fn / area[:, None]
    cen = verts[tris].mean(1)
    labels = np.array([classify(cen[i], fnu[i]) for i in range(len(tris))])
    cos_lim = np.cos(np.radians(sharp_deg))
    for finish in sorted(set(labels)):
        sel = np.where(labels == finish)[0]
        # smooth normals among faces of the same finish sharing a vertex, within the angle limit
        by_vertex = {}
        for f in sel:
            for v in tris[f]:
                by_vertex.setdefault(v, []).append(f)
        P, N, T = [], [], []
        for f in sel:
            tri = []
            for v in tris[f]:
                nsum = np.zeros(3)
                for g in by_vertex[v]:
                    if np.dot(fnu[g], fnu[f]) > cos_lim:
                        nsum += fn[g]
                tri.append(len(P))
                P.append(verts[v])
                N.append(nsum / max(np.linalg.norm(nsum), 1e-12))
            T.append(tri)
        mesh.add(finish, P, N, T)
    return mesh


def engrave(mesh, shape, z_top, depth, floor='engrave_fill', wall='engrave_wall'):
    """Pocket for engraved lettering: floor and walls below an opening left with top_cut."""
    prism(mesh, shape, z_top - depth, z_top, dict(top=floor, bottom=floor, wall=wall), cap_top=False)
