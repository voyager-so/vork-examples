#!/usr/bin/env python3
"""Build closed, real-world-scale alpine highway & scale-cue prop geometries for rockfall-v4:
  - Extended 260 m mountain pass asphalt road deck (road_deck)
  - Precast concrete Jersey road barrier (jersey_barrier) with exact convex hull
  - Galvanized steel W-beam highway guardrail rail & I-beam posts (wbeam_rail, wbeam_post)
  - European/Alpine roadside reflector delineator post (delineator_post, delineator_reflector)
  - Two photorealistic real-world-scale Alpine pass vehicles (suv_body/glass/trim/wheels/lights
    and wagon_body/glass/trim/wheels/lights) with smooth Catmull-Clark subdivided sheet metal,
    recessed tinted cabin glass, dark interior, rubber tires, 5-spoke metallic rims, and LED
    brake/headlights for unmistakable human scale on long lenses!
  - Sagging catenary power-line cables strung between the highway electricity poles.

Usage (from project root):
  python3 scene/build_props.py
"""
import json
import math
from pathlib import Path
import numpy as np

OUT_DIR = Path("generated/props")


def write_mesh_bin(pos, nor, uv, idx, out_path: Path):
    pos = np.asarray(pos, dtype=np.float32)
    nor = np.asarray(nor, dtype=np.float32)
    uv = np.asarray(uv, dtype=np.float32)
    idx = np.asarray(idx, dtype=np.uint32).reshape(-1)
    pb = pos.astype("<f4").tobytes()
    nb = nor.astype("<f4").tobytes()
    ub = uv.astype("<f4").tobytes()
    ib = idx.astype("<u4").tobytes()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(pb + nb + ub + ib)
    return {
        "bin": str(out_path),
        "vcount": int(len(pos)),
        "icount": int(len(idx)),
        "off_pos": 0,
        "off_nor": len(pb),
        "off_uv": len(pb) + len(nb),
        "off_idx": len(pb) + len(nb) + len(ub),
    }


def compute_smooth_normals(pos, tris):
    pos = np.asarray(pos, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    nor = np.zeros_like(pos)
    e1 = pos[tris[:, 1]] - pos[tris[:, 0]]
    e2 = pos[tris[:, 2]] - pos[tris[:, 0]]
    fn = np.cross(e1, e2)
    for k in range(3):
        np.add.at(nor, tris[:, k], fn)
    nl = np.linalg.norm(nor, axis=1, keepdims=True)
    nor = np.where(nl > 1e-9, nor / np.maximum(nl, 1e-9), np.array([0.0, 1.0, 0.0]))
    return nor.astype(np.float32)


def build_closed_prism(profile_xy, z_len, out_path: Path):
    pts = np.asarray(profile_xy, dtype=np.float64)
    n = len(pts)
    hz = z_len * 0.5
    verts, norms, uvs, tris = [], [], [], []

    def add_quad(p0, p1, p2, p3, u0, u1, v0, v1):
        nr = np.cross(p1 - p0, p2 - p0)
        nr = nr / max(np.linalg.norm(nr), 1e-12)
        base = len(verts)
        verts.extend([p0, p1, p2, p3])
        norms.extend([nr, nr, nr, nr])
        uvs.extend([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
        tris.append([base, base + 1, base + 2])
        tris.append([base, base + 2, base + 3])

    perim = 0.0
    for i in range(n):
        j = (i + 1) % n
        seg = float(np.linalg.norm(pts[j] - pts[i]))
        add_quad(
            np.array([pts[i, 0], pts[i, 1], -hz]),
            np.array([pts[j, 0], pts[j, 1], -hz]),
            np.array([pts[j, 0], pts[j, 1], +hz]),
            np.array([pts[i, 0], pts[i, 1], +hz]),
            perim, perim + seg, 0.0, z_len,
        )
        perim += seg

    cx, cy = pts.mean(axis=0)
    for sign_z in (+1.0, -1.0):
        base = len(verts)
        verts.append(np.array([cx, cy, sign_z * hz]))
        norms.append(np.array([0.0, 0.0, sign_z]))
        uvs.append([cx, cy])
        for i in range(n):
            verts.append(np.array([pts[i, 0], pts[i, 1], sign_z * hz]))
            norms.append(np.array([0.0, 0.0, sign_z]))
            uvs.append([pts[i, 0], pts[i, 1]])
        for i in range(n):
            j = (i + 1) % n
            if sign_z > 0:
                tris.append([base, base + 1 + i, base + 1 + j])
            else:
                tris.append([base, base + 1 + j, base + 1 + i])

    pos = np.asarray(verts, dtype=np.float32)
    idx = np.asarray(tris, dtype=np.uint32)
    v0, v1, v2 = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if vol < 0:
        idx = idx[:, [0, 2, 1]]
        norms = [(-np.asarray(nv)).tolist() for nv in norms]
        vol = -vol
    info = write_mesh_bin(pos, norms, uvs, idx, out_path)
    info["vol"] = vol
    info["hull"] = [[round(float(px), 5), round(float(py), 5), round(float(z), 5)] for z in (-hz, +hz) for px, py in pts]
    return info


class MeshBuilder:
    def __init__(self):
        self.v = []
        self.n = []
        self.uv = []
        self.t = []

    def add_box(self, center, size, rot_y=0.0, rot_x=0.0):
        cx, cy, cz = center
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        R = np.eye(3)
        if abs(rot_y) > 1e-8:
            c, s = math.cos(rot_y), math.sin(rot_y)
            R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ R
        if abs(rot_x) > 1e-8:
            c, s = math.cos(rot_x), math.sin(rot_x)
            R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ R
        faces = [
            ((+1, 0, 0), [(+hx, -hy, -hz), (+hx, -hy, +hz), (+hx, +hy, +hz), (+hx, +hy, -hz)]),
            ((-1, 0, 0), [(-hx, -hy, +hz), (-hx, -hy, -hz), (-hx, +hy, -hz), (-hx, +hy, +hz)]),
            ((0, +1, 0), [(-hx, +hy, -hz), (+hx, +hy, -hz), (+hx, +hy, +hz), (-hx, +hy, +hz)]),
            ((0, -1, 0), [(-hx, -hy, +hz), (+hx, -hy, +hz), (+hx, -hy, -hz), (-hx, -hy, -hz)]),
            ((0, 0, +1), [(+hx, -hy, +hz), (-hx, -hy, +hz), (-hx, +hy, +hz), (+hx, +hy, +hz)]),
            ((0, 0, -1), [(-hx, -hy, -hz), (+hx, -hy, -hz), (+hx, +hy, -hz), (-hx, +hy, -hz)]),
        ]
        for nr, pts in faces:
            base = len(self.v)
            rn = R @ np.array(nr, dtype=np.float64)
            for k, p in enumerate(pts):
                wp = R @ np.array(p, dtype=np.float64) + np.array([cx, cy, cz])
                self.v.append(wp)
                self.n.append(rn)
                self.uv.append([(k in (1, 2)) * 1.0, (k in (2, 3)) * 1.0])
            self.t.append([base, base + 1, base + 2])
            self.t.append([base, base + 2, base + 3])

    def add_cylinder_x(self, center, radius, width, segs=28, bevel=0.04):
        """Smooth beveled cylinder along X axis (ideal for wheels/tires)."""
        cx, cy, cz = center
        hw = width * 0.5
        b = min(bevel, radius * 0.35, hw * 0.45)
        rings = [
            (-hw, 0.0),
            (-hw, radius - b),
            (-hw + b * 0.4, radius - b * 0.25),
            (-hw + b, radius),
            (+hw - b, radius),
            (+hw - b * 0.4, radius - b * 0.25),
            (+hw, radius - b),
            (+hw, 0.0),
        ]
        base = len(self.v)
        pts = []
        tris = []
        for rx, rr in rings:
            for s in range(segs):
                a = 2.0 * math.pi * s / segs
                pts.append([cx + rx, cy + rr * math.cos(a), cz + rr * math.sin(a)])
        for ri in range(len(rings) - 1):
            r0 = ri * segs
            r1 = (ri + 1) * segs
            for s in range(segs):
                sn = (s + 1) % segs
                tris.append([r0 + s, r0 + sn, r1 + sn])
                tris.append([r0 + s, r1 + sn, r1 + s])
        pts_arr = np.asarray(pts, dtype=np.float64)
        tris_arr = np.asarray(tris, dtype=np.int64)
        # Ensure outward normals
        v0, v1, v2 = pts_arr[tris_arr[:, 0]], pts_arr[tris_arr[:, 1]], pts_arr[tris_arr[:, 2]]
        vol = float(np.sum(np.einsum("ij,ij->i", v0 - np.array([cx, cy, cz]), np.cross(v1 - v0, v2 - v0))) / 6.0)
        if vol < 0:
            tris_arr = tris_arr[:, [0, 2, 1]]
        nor_arr = compute_smooth_normals(pts_arr, tris_arr)
        for p, nr in zip(pts_arr, nor_arr):
            self.v.append(p)
            self.n.append(nr)
            self.uv.append([0.0, 0.0])
        for tri in tris_arr:
            self.t.append([base + int(tri[0]), base + int(tri[1]), base + int(tri[2])])

    def add_lofted_shell(self, stations, smooth=True):
        """Build a closed smooth lofted mesh from a list of (z, ring_xy) cross-sections
        (front-to-back along Z, each ring has M points ordered CCW around +Z)."""
        n_st = len(stations)
        m = len(stations[0][1])
        pts = []
        tris = []
        for z, ring in stations:
            for x, y in ring:
                pts.append([x, y, z])
        # Side quads
        for si in range(n_st - 1):
            r0 = si * m
            r1 = (si + 1) * m
            for j in range(m):
                jn = (j + 1) % m
                tris.append([r0 + j, r0 + jn, r1 + jn])
                tris.append([r0 + j, r1 + jn, r1 + j])
        # Cap ends
        for end_i, flip in ((0, True), (n_st - 1, False)):
            z, ring = stations[end_i]
            cx = float(np.mean([p[0] for p in ring]))
            cy = float(np.mean([p[1] for p in ring]))
            c_idx = len(pts)
            pts.append([cx, cy, z])
            r0 = end_i * m
            for j in range(m):
                jn = (j + 1) % m
                if flip:
                    tris.append([c_idx, r0 + jn, r0 + j])
                else:
                    tris.append([c_idx, r0 + j, r0 + jn])

        pts_arr = np.asarray(pts, dtype=np.float64)
        tris_arr = np.asarray(tris, dtype=np.int64)
        center = pts_arr.mean(axis=0)
        v0, v1, v2 = pts_arr[tris_arr[:, 0]], pts_arr[tris_arr[:, 1]], pts_arr[tris_arr[:, 2]]
        vol = float(np.sum(np.einsum("ij,ij->i", v0 - center, np.cross(v1 - v0, v2 - v0))) / 6.0)
        if vol < 0:
            tris_arr = tris_arr[:, [0, 2, 1]]

        base = len(self.v)
        nor_arr = compute_smooth_normals(pts_arr, tris_arr) if smooth else compute_smooth_normals(pts_arr, tris_arr)
        for p, nr in zip(pts_arr, nor_arr):
            self.v.append(p)
            self.n.append(nr)
            self.uv.append([p[2] * 0.25, p[1] * 0.5])
        for tri in tris_arr:
            self.t.append([base + int(tri[0]), base + int(tri[1]), base + int(tri[2])])

    def add_tube(self, path_pts, radius, segs=8):
        """Closed smooth tube along a 3D polyline (for power cables, roof rails, etc.)."""
        path_pts = np.asarray(path_pts, dtype=np.float64)
        n = len(path_pts)
        pts = []
        tris = []
        for i in range(n):
            p = path_pts[i]
            if i == 0:
                t = path_pts[1] - path_pts[0]
            elif i == n - 1:
                t = path_pts[-1] - path_pts[-2]
            else:
                t = path_pts[i + 1] - path_pts[i - 1]
            t = t / max(np.linalg.norm(t), 1e-9)
            up = np.array([0.0, 1.0, 0.0]) if abs(t[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
            u = np.cross(up, t)
            u /= max(np.linalg.norm(u), 1e-9)
            v = np.cross(t, u)
            for s in range(segs):
                a = 2.0 * math.pi * s / segs
                pts.append(p + radius * (math.cos(a) * u + math.sin(a) * v))
        for i in range(n - 1):
            r0 = i * segs
            r1 = (i + 1) * segs
            for s in range(segs):
                sn = (s + 1) % segs
                tris.append([r0 + s, r0 + sn, r1 + sn])
                tris.append([r0 + s, r1 + sn, r1 + s])
        pts_arr = np.asarray(pts, dtype=np.float64)
        tris_arr = np.asarray(tris, dtype=np.int64)
        nor_arr = compute_smooth_normals(pts_arr, tris_arr)
        base = len(self.v)
        for p, nr in zip(pts_arr, nor_arr):
            self.v.append(p)
            self.n.append(nr)
            self.uv.append([0.0, 0.0])
        for tri in tris_arr:
            self.t.append([base + int(tri[0]), base + int(tri[1]), base + int(tri[2])])

    def export(self, out_path: Path):
        return write_mesh_bin(self.v, self.n, self.uv, self.t, out_path)


def make_superellipse_ring(w_bot, w_mid, w_top, y_bot, y_mid, y_top, n_side=12):
    """Smooth automotive cross-section ring (2*n_side points around X-Y plane, CCW)."""
    # Right side bottom -> mid -> top, then left side top -> mid -> bottom
    pts = []
    # Bottom edge right
    pts.append((0.0, y_bot))
    pts.append((w_bot * 0.72, y_bot + 0.01))
    pts.append((w_bot * 0.96, y_bot + 0.06))
    pts.append((w_mid, y_mid - 0.14))
    pts.append((w_mid, y_mid))
    pts.append((w_mid * 0.96, y_mid + (y_top - y_mid) * 0.35))
    pts.append((w_top * 0.98, y_top - 0.06))
    pts.append((w_top * 0.72, y_top))
    pts.append((0.0, y_top + 0.015))
    # Mirror left side
    for x, y in reversed(pts[1:-1]):
        pts.append((-x, y))
    return pts


def build_alpine_vehicle(prefix: str, suv: bool, out_dir: Path):
    """Build a crisp, realistic European alpine SUV or station wagon centered at origin,
    tires resting cleanly at Y=0.0, facing -Z (so rear brake lights face +Z camera!)."""
    # Real-world dimensions (metres):
    # SUV: 4.62 m long, 1.88 m wide, 1.66 m tall | Wagon: 4.52 m long, 1.82 m wide, 1.50 m tall
    L = 4.62 if suv else 4.52
    W = 0.94 if suv else 0.91      # half-width
    H_roof = 1.66 if suv else 1.50
    H_belt = 1.08 if suv else 0.96
    H_hood = 0.98 if suv else 0.86
    H_clr = 0.25 if suv else 0.19
    wheel_r = 0.37 if suv else 0.33
    wheel_w = 0.245 if suv else 0.225
    wb_front = -1.42
    wb_rear = +1.36

    # 1. Main Painted Sculpted Body Shell (smooth lofted lower body + greenhouse pillars)
    body = MeshBuilder()
    # Lower body stations along Z (from front bumper -2.31 to rear bumper +2.31)
    lower_st = [
        (-L * 0.50, make_superellipse_ring(W * 0.62, W * 0.76, W * 0.68, H_clr + 0.10, H_clr + 0.34, H_hood - 0.24)),
        (-L * 0.47, make_superellipse_ring(W * 0.84, W * 0.94, W * 0.86, H_clr + 0.02, H_clr + 0.42, H_hood - 0.07)),
        (-L * 0.38, make_superellipse_ring(W * 0.93, W * 1.00, W * 0.92, H_clr,        H_clr + 0.48, H_hood)),
        (-L * 0.18, make_superellipse_ring(W * 0.94, W * 1.00, W * 0.94, H_clr,        H_clr + 0.52, H_belt)),
        (+L * 0.08, make_superellipse_ring(W * 0.94, W * 1.00, W * 0.94, H_clr,        H_clr + 0.52, H_belt + 0.02)),
        (+L * 0.34, make_superellipse_ring(W * 0.93, W * 1.00, W * 0.93, H_clr + 0.01, H_clr + 0.54, H_belt + 0.04)),
        (+L * 0.46, make_superellipse_ring(W * 0.86, W * 0.95, W * 0.88, H_clr + 0.05, H_clr + 0.48, H_belt + 0.02)),
        (+L * 0.50, make_superellipse_ring(W * 0.66, W * 0.80, W * 0.74, H_clr + 0.12, H_clr + 0.38, H_belt - 0.06)),
    ]
    body.add_lofted_shell(lower_st)

    # Painted roof cap (slightly inset above greenhouse glass)
    roof_st = [
        (-0.34, make_superellipse_ring(W * 0.73, W * 0.74, W * 0.69, H_roof - 0.06, H_roof - 0.03, H_roof)),
        (+0.35, make_superellipse_ring(W * 0.75, W * 0.76, W * 0.71, H_roof - 0.05, H_roof - 0.02, H_roof + 0.015)),
        (+1.32, make_superellipse_ring(W * 0.74, W * 0.75, W * 0.70, H_roof - 0.06, H_roof - 0.02, H_roof)),
        (+1.76, make_superellipse_ring(W * 0.70, W * 0.71, W * 0.66, H_roof - 0.09, H_roof - 0.05, H_roof - 0.02)),
    ]
    body.add_lofted_shell(roof_st)

    # Painted A-pillars, C/D-pillars, and side mirrors
    for sx in (-1.0, +1.0):
        # A-pillar
        body.add_tube([[sx * (W * 0.82), H_belt - 0.02, -0.96], [sx * (W * 0.71), H_roof - 0.04, -0.30]], 0.042, 8)
        # B-pillar (dark trim gets main one, subtle upper frame)
        # C-pillar / D-pillar
        body.add_tube([[sx * (W * 0.82), H_belt, 1.15], [sx * (W * 0.71), H_roof - 0.04, 1.32]], 0.052, 8)
        body.add_tube([[sx * (W * 0.81), H_belt + 0.02, 1.98], [sx * (W * 0.69), H_roof - 0.06, 1.72]], 0.062, 8)

    # 2. Dark Tinted Automotive Glass Greenhouse (windshield, side windows, rear window)
    glass = MeshBuilder()
    glass_st = [
        (-0.98, make_superellipse_ring(W * 0.84, W * 0.83, W * 0.81, H_belt - 0.03, H_belt + 0.02, H_belt + 0.05)),
        (-0.34, make_superellipse_ring(W * 0.84, W * 0.80, W * 0.71, H_belt - 0.03, (H_belt + H_roof) * 0.5, H_roof - 0.03)),
        (+0.65, make_superellipse_ring(W * 0.84, W * 0.81, W * 0.72, H_belt - 0.02, (H_belt + H_roof) * 0.5, H_roof - 0.02)),
        (+1.72, make_superellipse_ring(W * 0.83, W * 0.79, W * 0.70, H_belt - 0.01, (H_belt + H_roof) * 0.5, H_roof - 0.04)),
        (+2.06, make_superellipse_ring(W * 0.80, W * 0.79, W * 0.76, H_belt - 0.01, H_belt + 0.05, H_belt + 0.10)),
    ]
    glass.add_lofted_shell(glass_st)

    # 3. Black Matte Plastic Trim, Bumpers, Grille, Roof Rails, B-Pillars, Interior Cabin, Tires
    trim = MeshBuilder()
    # Front & rear bumper lower valence + grille
    trim.add_box([0.0, H_clr + 0.16, -L * 0.502], [W * 1.48, 0.24, 0.10])
    trim.add_box([0.0, H_hood - 0.22, -L * 0.495], [W * 1.05, 0.24, 0.08])
    trim.add_box([0.0, H_clr + 0.15, +L * 0.502], [W * 1.56, 0.24, 0.10])
    # Underbody chassis & dark interior cabin block (prevents see-through void!)
    trim.add_box([0.0, H_clr + 0.04, 0.0], [W * 1.62, 0.16, L * 0.86])
    trim.add_box([0.0, H_belt + 0.16, 0.35], [W * 1.38, (H_roof - H_belt) * 0.72, 2.10])
    # Roof rails & B-pillars
    for sx in (-1.0, +1.0):
        trim.add_tube([[sx * (W * 0.62), H_roof + 0.03, -0.22], [sx * (W * 0.62), H_roof + 0.035, 1.55]], 0.022, 6)
        trim.add_box([sx * (W * 0.79), (H_belt + H_roof) * 0.5, 0.22], [0.05, H_roof - H_belt - 0.05, 0.11])
        # Sleek dark side mirrors
        trim.add_box([sx * (W + 0.08), H_belt + 0.07, -0.66], [0.14, 0.08, 0.10])
        # Wheel-arch fender flares
        for wz in (wb_front, wb_rear):
            trim.add_cylinder_x([sx * (W - 0.04), wheel_r, wz], wheel_r + 0.045, 0.14, segs=22, bevel=0.02)
            # Rubber tire
            trim.add_cylinder_x([sx * (W - 0.11), wheel_r, wz], wheel_r, wheel_w, segs=28, bevel=0.045)

    # 4. Metallic Alloy Rims + Exhaust Tip
    metal = MeshBuilder()
    for sx in (-1.0, +1.0):
        for wz in (wb_front, wb_rear):
            metal.add_cylinder_x([sx * (W - 0.095), wheel_r, wz], wheel_r * 0.62, wheel_w + 0.015, segs=20, bevel=0.02)
    metal.add_box([W * 0.55, H_clr + 0.04, +L * 0.505], [0.12, 0.07, 0.12])

    # 5. Sleek Recessed Crimson LED Tail / Brake Lights (+ slim roof-spoiler third brake bar!)
    brakes = MeshBuilder()
    for sx in (-1.0, +1.0):
        brakes.add_box([sx * (W * 0.66), H_belt - 0.08, +L * 0.493], [0.34, 0.048, 0.042])
        brakes.add_box([sx * (W * 0.44), H_belt - 0.08, +L * 0.495], [0.16, 0.032, 0.038])
    # Slim high-mount third brake light tucked cleanly into top roof spoiler lip
    brakes.add_box([0.0, H_roof - 0.036, +1.76], [0.26, 0.014, 0.022])
    # Rear wiper blade & dark license plate recess trim
    trim.add_box([0.0, H_belt + 0.08, +2.05], [0.34, 0.022, 0.025])
    trim.add_box([0.0, H_clr + 0.40, +L * 0.498], [0.62, 0.15, 0.025])

    # 5b. Amber Hazard Flasher Lenses (outer rear corners + outer front corners -> animated blinking!)
    hazards = MeshBuilder()
    for sx in (-1.0, +1.0):
        hazards.add_box([sx * (W * 0.82), H_belt - 0.135, +L * 0.491], [0.16, 0.042, 0.048])
        hazards.add_box([sx * (W * 0.82), H_hood - 0.245, -L * 0.486], [0.16, 0.045, 0.058])

    # 6. Warm-White Headlights + White Alpine License Plates
    headlights = MeshBuilder()
    for sx in (-1.0, +1.0):
        headlights.add_box([sx * (W * 0.68), H_hood - 0.18, -L * 0.488], [0.38, 0.11, 0.06])
    plates = MeshBuilder()
    plates.add_box([0.0, H_clr + 0.40, +L * 0.506], [0.52, 0.11, 0.02])
    plates.add_box([0.0, H_clr + 0.24, -L * 0.508], [0.52, 0.11, 0.02])

    return {
        "body": body.export(out_dir / f"{prefix}_body.bin"),
        "glass": glass.export(out_dir / f"{prefix}_glass.bin"),
        "trim": trim.export(out_dir / f"{prefix}_trim.bin"),
        "metal": metal.export(out_dir / f"{prefix}_metal.bin"),
        "brakes": brakes.export(out_dir / f"{prefix}_brakes.bin"),
        "hazards": hazards.export(out_dir / f"{prefix}_hazards.bin"),
        "headlights": headlights.export(out_dir / f"{prefix}_headlights.bin"),
        "plates": plates.export(out_dir / f"{prefix}_plates.bin"),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = {}

    # 1. Extended 260 m mountain pass asphalt highway deck (Z in [-130, +130])
    road_profile = [
        (13.0, -0.90),
        (23.7, -0.90),
        (23.7,  0.14),
        (23.4,  0.20),
        (15.2,  0.20),
        (14.5,  0.16),
        (13.0, -0.25),
    ]
    catalog["road_deck"] = build_closed_prism(road_profile, z_len=260.0, out_path=OUT_DIR / "road_deck.bin")

    # 2. Precast concrete Jersey barrier (0.62 m base, 0.90 m tall, 2.96 m long)
    jb_pts = np.array([
        (-0.31, -0.40),
        ( 0.31, -0.40),
        ( 0.31, -0.30),
        ( 0.18, -0.14),
        ( 0.11,  0.46),
        ( 0.09,  0.50),
        (-0.09,  0.50),
        (-0.11,  0.46),
        (-0.18, -0.14),
        (-0.31, -0.30),
    ], dtype=np.float64)
    jb_pts[:, 1] -= np.mean(jb_pts[:, 1])
    catalog["jersey_barrier"] = build_closed_prism(jb_pts, z_len=2.96, out_path=OUT_DIR / "jersey_barrier.bin")
    catalog["jersey_barrier"]["min_y"] = float(jb_pts[:, 1].min())

    # 3. Corrugated galvanized steel W-beam highway guardrail (12.0 m section, centered at local origin)
    # Authentic W-beam corrugated cross-section (0.31 m tall, 0.085 m deep)
    w_pts = [
        (-0.04, -0.155),
        (-0.01, -0.155),
        ( 0.04, -0.090),
        ( 0.04, -0.045),
        (-0.02,  0.000),
        ( 0.04,  0.045),
        ( 0.04,  0.090),
        (-0.01,  0.155),
        (-0.04,  0.155),
        ( 0.01,  0.085),
        ( 0.01,  0.050),
        (-0.045, 0.000),
        ( 0.01, -0.050),
        ( 0.01, -0.085),
    ]
    catalog["wbeam_rail"] = build_closed_prism(w_pts, z_len=12.0, out_path=OUT_DIR / "wbeam_rail.bin")

    # 4. Galvanized I-beam guardrail support post (1.15 m tall, embeds below road edge)
    post_b = MeshBuilder()
    post_b.add_box([0.0, 0.0, 0.0], [0.11, 1.15, 0.025])
    post_b.add_box([0.05, 0.0, 0.0], [0.02, 1.15, 0.09])
    post_b.add_box([-0.05, 0.0, 0.0], [0.02, 1.15, 0.09])
    # Spacer blockout
    post_b.add_box([-0.10, 0.25, 0.0], [0.14, 0.30, 0.11])
    catalog["wbeam_post"] = post_b.export(OUT_DIR / "wbeam_post.bin")

    # 5. European/Alpine roadside white snow/edge delineator post + reflective strip
    del_body = MeshBuilder()
    del_body.add_box([0.0, 0.50, 0.0], [0.11, 1.00, 0.045])
    del_ref = MeshBuilder()
    del_ref.add_box([0.0, 0.84, 0.024], [0.095, 0.13, 0.008])
    del_ref.add_box([0.0, 0.84, -0.024], [0.095, 0.13, 0.008])
    catalog["delineator_post"] = del_body.export(OUT_DIR / "delineator_post.bin")
    catalog["delineator_reflector"] = del_ref.export(OUT_DIR / "delineator_reflector.bin")

    # 6. Two Realistic Alpine Pass Vehicles (SUV & Station Wagon)
    catalog["car_suv"] = build_alpine_vehicle("car_suv", suv=True, out_dir=OUT_DIR)
    catalog["car_wagon"] = build_alpine_vehicle("car_wagon", suv=False, out_dir=OUT_DIR)

    # 7. Realistic Alpine Wooden Utility Power Pole (10.2 m tall, timber crossarm, steel braces, ceramic insulators)
    pole_wood = MeshBuilder()
    # Tapered wooden pole from y=-1.5 (buried in embankment) to y=10.05
    pole_pts = [[0.0, -1.5, 0.0], [0.0, 10.05, 0.0]]
    # Build tapered cylinder manually via lofted rings along Y
    p_segs = 14
    p_rings = [(-1.5, 0.165), (0.0, 0.155), (5.0, 0.132), (9.5, 0.112), (10.05, 0.108)]
    p_verts, p_tris = [], []
    for py, pr in p_rings:
        for s in range(p_segs):
            a = 2.0 * math.pi * s / p_segs
            p_verts.append([pr * math.cos(a), py, pr * math.sin(a)])
    for ri in range(len(p_rings) - 1):
        r0, r1 = ri * p_segs, (ri + 1) * p_segs
        for s in range(p_segs):
            sn = (s + 1) % p_segs
            p_tris.append([r0 + s, r0 + sn, r1 + sn])
            p_tris.append([r0 + s, r1 + sn, r1 + s])
    # Top cap
    tc = len(p_verts)
    p_verts.append([0.0, 10.08, 0.0])
    rtop = (len(p_rings) - 1) * p_segs
    for s in range(p_segs):
        p_tris.append([tc, rtop + s, rtop + (s + 1) % p_segs])
    p_arr = np.asarray(p_verts, dtype=np.float64)
    pt_arr = np.asarray(p_tris, dtype=np.int64)
    pn_arr = compute_smooth_normals(p_arr, pt_arr)
    for p, nr in zip(p_arr, pn_arr):
        pole_wood.v.append(p)
        pole_wood.n.append(nr)
        pole_wood.uv.append([math.atan2(p[2], p[0]) / math.pi, p[1] * 0.4])
    for tri in pt_arr:
        pole_wood.t.append([int(tri[0]), int(tri[1]), int(tri[2])])
    # Timber crossarm (2.10 m wide along X at y=9.42)
    pole_wood.add_box([0.0, 9.42, 0.14], [2.10, 0.13, 0.11])
    catalog["utility_pole_wood"] = pole_wood.export(OUT_DIR / "utility_pole_wood.bin")

    pole_steel = MeshBuilder()
    # Diagonal steel V-braces supporting crossarm + center top pin + pole bands
    pole_steel.add_tube([[0.0, 8.65, 0.12], [-0.62, 9.38, 0.14]], 0.018, 6)
    pole_steel.add_tube([[0.0, 8.65, 0.12], [+0.62, 9.38, 0.14]], 0.018, 6)
    pole_steel.add_box([0.0, 9.42, 0.0], [0.26, 0.16, 0.28])
    pole_steel.add_box([0.0, 8.65, 0.0], [0.28, 0.07, 0.28])
    # Steel insulator pins at (-0.85, 9.54), (0.0, 9.80), (+0.85, 9.54)
    pole_steel.add_box([-0.85, 9.56, 0.14], [0.025, 0.18, 0.025])
    pole_steel.add_box([+0.85, 9.56, 0.14], [0.025, 0.18, 0.025])
    pole_steel.add_box([0.0, 10.12, 0.0], [0.028, 0.16, 0.028])
    catalog["utility_pole_steel"] = pole_steel.export(OUT_DIR / "utility_pole_steel.bin")

    pole_ceramic = MeshBuilder()
    for ix, iy, iz in [(-0.85, 9.65, 0.14), (0.0, 9.90, 0.0), (+0.85, 9.65, 0.14)]:
        pole_ceramic.add_box([ix, iy, iz], [0.11, 0.13, 0.11])
        pole_ceramic.add_box([ix, iy - 0.04, iz], [0.15, 0.035, 0.15])
    catalog["utility_pole_ceramic"] = pole_ceramic.export(OUT_DIR / "utility_pole_ceramic.bin")

    # 8. Overhead sagging catenary power lines spanning Z in [-85, +85] along X = 23.85 (outer road verge)
    # Pole spacing 34 m: Z = -85, -51, -17, +17, +51, +85; insulators at y = 0.20 + 9.65 / 9.90
    cables = MeshBuilder()
    pole_zs = [-85.0, -51.0, -17.0, 17.0, 51.0, 85.0]
    wire_offsets = [(-0.85, 9.65), (0.0, 9.90), (+0.85, 9.65)]
    for si in range(len(pole_zs) - 1):
        z0, z1 = pole_zs[si], pole_zs[si + 1]
        for wx, wy in wire_offsets:
            pts = []
            for k in range(25):
                u = k / 24.0
                z = z0 + (z1 - z0) * u
                sag = 1.15 * 4.0 * u * (1.0 - u)
                pts.append([23.85 + wx, 0.20 + wy - sag, z])
            cables.add_tube(pts, radius=0.022, segs=6)
    catalog["power_cables"] = cables.export(OUT_DIR / "power_cables.bin")

    (OUT_DIR / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    print(f"OK wrote {OUT_DIR/'catalog.json'} with {len(catalog)} prop assemblies")


if __name__ == "__main__":
    main()
