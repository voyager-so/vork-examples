"""The moth: a fuzzy body, feathered antennae, and two wing pairs that flap about the body axis.

Moth local frame: +Z forward (head), +Y up, +X to its left. Wings hinge on the body's long axis.
Wingspan about 6 cm: a big, soft, pale moth so it reads next to Pip.
"""
import math
import numpy as np
from mesh import Mesh, merge, T, S, Rx, Ry, Rz, sphere, tube, recompute_normals
from noise import spectral, to_u8, lin2srgb


def wing_outline():
    """Forewing + hindwing outline (left wing, x>0), as a polygon in the XZ plane, hinge on x = 0."""
    fore = [(0.0, 0.006), (0.006, 0.010), (0.016, 0.013), (0.026, 0.0125), (0.032, 0.008), (0.031, 0.002),
            (0.026, -0.004), (0.016, -0.005), (0.006, -0.003), (0.0, -0.002)]
    hind = [(0.0, -0.002), (0.008, -0.004), (0.019, -0.008), (0.021, -0.014), (0.016, -0.02), (0.008, -0.019),
            (0.002, -0.012), (0.0, -0.006)]
    return np.array(fore), np.array(hind)


def poly_mesh(pts, n_ring=6):
    """Triangulate a star-shaped polygon with interior rings (for smooth bending)."""
    pts = np.asarray(pts, float)
    c = pts.mean(0)
    rings = []
    for k in range(1, n_ring + 1):
        f = k / n_ring
        rings.append(c + (pts - c) * f)
    P = [c]; idx = []
    m = len(pts)
    for r in rings:
        P += list(r)
    P = np.array(P)
    for j in range(m):
        idx += [0, 1 + j, 1 + (j + 1) % m]
    for k in range(n_ring - 1):
        a0 = 1 + k * m; b0 = 1 + (k + 1) * m
        for j in range(m):
            j1 = (j + 1) % m
            idx += [a0 + j, b0 + j, b0 + j1, a0 + j, b0 + j1, a0 + j1]
    P3 = np.c_[P[:, 0], np.zeros(len(P)), P[:, 1]]
    return Mesh(P3, np.tile([0, 1, 0], (len(P3), 1)), None, idx)


def wing_mesh(side=1):
    fore, hind = wing_outline()
    f = poly_mesh(fore); h = poly_mesh(hind)
    w = merge([h.xf(T(0, -0.0003, 0)), f])
    # gentle camber, uv = planar over the wing bounds (texture covers both wings)
    p = w.p.astype(np.float64)
    p[:, 1] += 0.0025 * np.sin(np.clip(p[:, 0] / 0.032, 0, 1) * math.pi * 0.8)
    w.p = p.astype(np.float32)
    w.uv = np.c_[p[:, 0] / 0.034, 0.5 - p[:, 2] / 0.04].astype(np.float32)
    # orient normals up
    fidx = w.idx.reshape(-1, 3)
    fn = np.cross(w.p[fidx[:, 1]] - w.p[fidx[:, 0]], w.p[fidx[:, 2]] - w.p[fidx[:, 0]])
    flip = fn[:, 1] < 0
    fidx[flip] = fidx[flip][:, ::-1]
    w.idx = fidx.reshape(-1)
    w = recompute_normals(w)
    if side < 0:
        w = w.xf(S(-1, 1, 1))
    return w


def wing_texture(n=512):
    """Wing pattern: dusty cream with soft brown bands, an eyespot on the forewing, darker veins. RGBA-free (opaque)."""
    u = (np.arange(n) + 0.5) / n
    U, V = np.meshgrid(u, u)
    x = U * 0.034; z = (0.5 - V) * 0.04
    base = np.array([0.62, 0.55, 0.43])
    col = np.ones((n, n, 3)) * base
    nz = spectral(n, 2.2, seed=5, fmin=2)
    col *= (1 + 0.08 * nz[..., None])
    # bands across the forewing
    band = np.exp(-((np.hypot(x, z - 0.003) - 0.02) / 0.0018) ** 2)
    band2 = np.exp(-((np.hypot(x, z - 0.003) - 0.011) / 0.0014) ** 2)
    col *= (1 - 0.35 * band[..., None] * np.array([1, 1.1, 1.3]))
    col *= (1 - 0.25 * band2[..., None])
    # eyespot
    d = np.hypot(x - 0.019, z - 0.006)
    col = np.where((d < 0.0028)[..., None], col * 0.45, col)
    col = np.where(((d > 0.0028) & (d < 0.0036))[..., None], col * 1.15, col)
    # hindwing paler with a warm flush
    hind = z < -0.002
    col[hind] = col[hind] * np.array([1.06, 1.0, 0.9])
    # veins: radial lines from the hinge
    ang = np.arctan2(z, x)
    veins = np.abs(np.sin(ang * 9)) < 0.05
    col[veins] *= 0.82
    # dusty edge fringe darker
    return np.clip(col, 0, 1)


def body_parts():
    thorax = sphere(1, 32, 16, scale=(0.0042, 0.0042, 0.005)).xf(T(0, 0, 0.002))
    abdomen = sphere(1, 32, 16, scale=(0.0036, 0.0034, 0.0085)).xf(T(0, -0.0006, -0.0095) @ Rx(0.1))
    head = sphere(1, 24, 12, scale=(0.0032, 0.003, 0.0026)).xf(T(0, 0.0004, 0.0078))
    eyes = [sphere(0.0013, 16, 8).xf(T(s * 0.0024, 0.0008, 0.0088)) for s in (-1, 1)]
    ant = []
    for s in (-1, 1):
        pts = [[s * (0.001 + 0.007 * t), 0.002 + 0.006 * t - 0.002 * t * t, 0.009 + 0.008 * t] for t in np.linspace(0, 1, 16)]
        ant.append(tube(pts, 0.0003, segs=6, radii=np.linspace(0.00045, 0.00022, 16)))
        # feathery comb: short barbs
        for t in np.linspace(0.1, 0.95, 12):
            b = np.array([s * (0.001 + 0.007 * t), 0.002 + 0.006 * t - 0.002 * t * t, 0.009 + 0.008 * t])
            for side in (-1, 1):
                ant.append(tube([b, b + np.array([side * 0.0009, 0.0002, -0.0006]) * (1.1 - t * 0.5)], 0.00012, segs=4, caps=False))
    legs = []
    for k, zz in enumerate((0.004, 0.0015, -0.001)):
        for s in (-1, 1):
            pts = [[s * 0.002, -0.002, zz], [s * 0.0055, -0.0035, zz + 0.001 * (1 - k)], [s * 0.0068, -0.0072, zz + 0.0016 * (1 - k)]]
            legs.append(tube(pts, 0.00035, segs=6))
    fuzz = merge([thorax, abdomen, head])
    return {"fuzz": fuzz, "eyes": merge(eyes), "ant": merge(ant + legs)}


FOOT_DROP = 0.0072   # legs reach this far below the body origin
