"""Set dressing that makes the alley lived-in: plaster patches, posters, a painted sign, shutters, wires, laundry,
bins, a bicycle, flower pots, a cat's bowl, weeds and moss, lit windows, a second drainpipe, the far street.

build(add_mesh, add_mat, add_img, out_tex) adds nodes through the callbacks given by scene.py.
"""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from mesh import (Mesh, merge, T, S, Rx, Ry, Rz, revolve, tube, box, rounded_box, sphere, torus, quad,
                  recompute_normals, grid_surface, superellipsoid)
from noise import Noise3, spectral, to_u8, lin2srgb
from textures import cached
import setpiece as SP

rng = np.random.default_rng(41)
N3 = Noise3(17)
W = SP.WALL_X
# Lettering for the posters and signs: DejaVu fonts bundled in scene/fonts (licence in scene/fonts/LICENSE).
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")


def font(name, size):
    return ImageFont.truetype(os.path.join(FONT_DIR, name), size)


def fit_font(d, text, name, size, width):
    """The font at `size`, or smaller so `text` fits in `width` pixels."""
    f = font(name, size)
    while d.textlength(text, font=f) > width and size > 8:
        size -= 2
        f = font(name, size)
    return f


def srgb(c):
    return SP.srgb(c)


def wall_frame(side, z, y, proud=0.0):
    """Matrix placing a local XY sheet (normal +Z) on wall `side` at (z, y), facing into the alley."""
    x = side * W - side * proud
    yaw = -math.pi / 2 if side > 0 else math.pi / 2
    return T(x, y, z) @ Ry(yaw)


def blob_sheet(w, h, seed, rings=26, n=160, rough=0.25):
    """Irregular patch outline (noisy ellipse) triangulated with interior rings; local XY, normal +Z."""
    r = np.random.default_rng(seed)
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    k = np.arange(1, 9)
    amp = r.normal(0, 1, 8) / k ** 1.2 * rough; ph = r.uniform(0, 6.3, 8)
    rr = 1 + (amp[None] * np.cos(k[None] * th[:, None] + ph[None])).sum(1)
    pts = np.c_[np.cos(th) * rr * w / 2, np.sin(th) * rr * h / 2]
    P = [np.zeros(2)]; idx = []
    for i in range(1, rings + 1):
        P += list(pts * i / rings)
    P = np.array(P)
    for j in range(n):
        idx += [0, 1 + j, 1 + (j + 1) % n]
    for i in range(rings - 1):
        a0 = 1 + i * n; b0 = 1 + (i + 1) * n
        for j in range(n):
            j1 = (j + 1) % n
            idx += [a0 + j, b0 + j, b0 + j1, a0 + j, b0 + j1, a0 + j1]
    P3 = np.c_[P, np.zeros(len(P))]
    m = Mesh(P3, np.tile([0, 0, 1.0], (len(P3), 1)), P3[:, :2], idx)
    edge = np.r_[0.0, np.repeat(np.arange(1, rings + 1) / rings, n)]
    return m, edge


# ------------------------------------------------------------------ textures
def poster_images(out):
    os.makedirs(out, exist_ok=True)
    specs = [("poster1", (214, 196, 160), (150, 40, 30), ["GRAND", "CIRCUS", "TONIGHT"], "DejaVuSerif-Bold.ttf"),
             ("poster2", (60, 80, 110), (230, 210, 170), ["DR. FELL'S", "TONIC", "cures all ills"], "DejaVuSerif.ttf"),
             ("poster3", (200, 150, 60), (40, 30, 25), ["DANCE", "SAT 8 PM"], "DejaVuSans-Bold.ttf"),
             ("poster4", (225, 215, 195), (30, 30, 30), ["LOST CAT", "answers to", "BISCUIT"], "DejaVuSerif-Bold.ttf")]
    for spec in specs:
        cached(out, [f"{spec[0]}_c.png", f"{spec[0]}_o.png"], lambda path, spec=spec: poster_image(path, *spec))
    cached(out, ["sign_c.png"], sign_image)
    imgs = {}
    for name in ("poster1", "poster2", "poster3", "poster4"):
        imgs[name + "_c"] = {"file": f"tex/{name}_c.png"}
        imgs[name + "_o"] = {"file": f"tex/{name}_o.png", "color_space": "Non-Color"}
    imgs["sign_c"] = {"file": "tex/sign_c.png"}
    return imgs


def poster_image(path, name, bg, fg, lines, face):
    """One aged, torn poster: colour and opacity maps."""
    Wd, Ht = 512, 720
    im = Image.new("RGB", (Wd, Ht), bg)
    d = ImageDraw.Draw(im)
    y = 60
    for i, ln in enumerate(lines):
        size = 120 if i == 0 or len(ln) < 8 else 64
        f = fit_font(d, ln, face, size, Wd - 70)
        tw = d.textlength(ln, font=f)
        d.text(((Wd - tw) / 2, y), ln, fill=fg, font=f)
        y += size + 40
    d.rectangle([24, 24, Wd - 24, Ht - 24], outline=fg, width=6)
    a = np.asarray(im).astype(np.float32) / 255
    # age: yellowing, blotches, fading, rain streaks
    nz = spectral(max(Wd, Ht), 2.2, seed=len(name) * 7, fmin=2)[:Ht, :Wd]
    streak = spectral(max(Wd, Ht), 1.5, seed=len(name) * 11, fmin=2, aniso=(1.0, 0.08))[:Ht, :Wd]
    a = a * (0.82 + 0.1 * nz[..., None]) + np.array([0.06, 0.04, -0.02]) * 0.6
    a = a * (1 - 0.18 * np.clip(streak, 0, 3)[..., None] * np.linspace(0.3, 1, Ht)[:, None, None])
    a = np.clip(a, 0, 1)
    # torn opacity: ragged edges, a torn-off corner
    op = np.ones((Ht, Wd))
    edge = spectral(max(Wd, Ht), 1.2, seed=len(name) * 13, fmin=4)[:Ht, :Wd]
    yy, xx = np.mgrid[0:Ht, 0:Wd]
    dist = np.minimum.reduce([xx, Wd - xx, yy, Ht - yy]).astype(np.float32)
    op[dist < 10 + 8 * edge] = 0
    tear = (xx / Wd + (Ht - yy) / Ht) < 0.38 + 0.05 * edge
    if name in ("poster1", "poster3"):
        op[tear] = 0
    Image.fromarray(to_u8(a)).save(path(f"{name}_c.png"))
    Image.fromarray(to_u8(op)).save(path(f"{name}_o.png"))


def sign_image(path):
    """The painted shop sign."""
    Wd, Ht = 1600, 300
    im = Image.new("RGB", (Wd, Ht), (32, 52, 44))
    d = ImageDraw.Draw(im)
    txt = "E. FLICKETT & SONS"
    f = fit_font(d, txt, "DejaVuSerif-Bold.ttf", 150, Wd - 120)
    tw = d.textlength(txt, font=f)
    d.text(((Wd - tw) / 2, 50), txt, fill=(206, 170, 96), font=f)
    f2 = font("DejaVuSerif-Italic.ttf", 54)
    t2 = "Lamps  -  Oil  -  Wicks"
    d.text(((Wd - d.textlength(t2, font=f2)) / 2, 215), t2, fill=(196, 180, 150), font=f2)
    d.rectangle([14, 14, Wd - 14, Ht - 14], outline=(206, 170, 96), width=8)
    a = np.asarray(im).astype(np.float32) / 255
    nz = spectral(Wd, 2.0, seed=77, fmin=3)[:Ht, :Wd]
    flake = spectral(Wd, 0.9, seed=78, fmin=20)[:Ht, :Wd] > 1.3
    wood = np.array([0.33, 0.26, 0.2])
    a = a * (0.8 + 0.12 * nz[..., None])
    a[flake] = wood * (0.8 + 0.2 * nz[flake][:, None])
    Image.fromarray(to_u8(a)).save(path("sign_c.png"))


# ------------------------------------------------------------------ pieces
def plaster_patches():
    """Patches of old lime render over the brick: pale and chalky, stained by run-off, crumbled away at the edges
    and in holes so the brick shows through. Not slabs: light, broken, thin."""
    out = []
    spots = [(-1, 0.9, 1.7, 1.3, 1.1), (-1, -8.2, 2.4, 2.2, 1.6), (-1, -13.5, 4.8, 1.8, 1.4), (-1, -4.6, 5.6, 1.2, 0.9),
             (1, -2.5, 3.4, 1.6, 1.2), (1, -9.8, 2.2, 2.6, 1.9), (1, -6.0, 5.2, 1.4, 1.0), (1, 1.2, 0.9, 1.1, 0.7),
             (1, -15.0, 3.0, 2.0, 1.5), (-1, -18.0, 2.0, 1.6, 1.4), (-1, -1.95, 2.55, 0.9, 0.7), (-1, -4.6, 1.2, 0.9, 0.7),
             (1, -3.0, 4.2, 1.5, 1.1)]
    for i, (side, z, y, w, h) in enumerate(spots):
        m, edge = blob_sheet(w, h, 100 + i, rings=40, n=220, rough=0.38)
        loc = m.p.astype(np.float64).copy()
        M = wall_frame(side, z, y, proud=0.008)
        m = m.xf(M)
        p = m.p.astype(np.float64)
        stain = N3.fbm(p * 1.3 + i, 5)
        fine = N3.fbm(p * 18.0 + i, 3)
        streak = N3.fbm(p * np.array([7.0, 0.35, 7.0]) + i * 3, 4)
        holes = N3.fbm(loc * 5.0 + i * 7.1, 4)
        # crumble: drop triangles near the rim (ragged edge) and in a few holes
        tri = m.idx.reshape(-1, 3)
        e = edge[tri].mean(1); hl = holes[tri].mean(1)
        keep = ~((e > 0.72) & (hl > 0.62 - (e - 0.72) * 2.6)) & ~(hl > 0.8)
        m.idx = tri[keep].reshape(-1)
        base = (srgb([176, 168, 150]) if i % 3 else srgb([180, 162, 132]))
        col = base[None] * (0.82 + 0.22 * stain[:, None]) * (0.9 + 0.12 * fine[:, None])
        col *= (1 - 0.32 * np.clip(streak * 1.3 - 0.1, 0, 1)[:, None])           # grey run-off streaks
        col *= (1 - 0.25 * edge[:, None] ** 4)                                   # grime caught at the broken rim
        m.col = col.astype(np.float32); m.rough = np.full(len(p), 0.9, np.float32)
        out.append(m)
    return merge(out)


def posters():
    out = []
    spots = [("poster1", 1, -0.1, 1.45, 0.0), ("poster2", -1, -1.5, 1.35, 0.06), ("poster3", 1, 0.55, 1.3, -0.08),
             ("poster1", -1, -2.95, 2.0, -0.04), ("poster2", -1, -4.15, 1.45, 0.05), ("poster3", 1, -2.9, 1.35, 0.03),
             ("poster4", -1, -2.2, 1.25, 0.03), ("poster1", -1, -11.6, 1.5, -0.05), ("poster3", 1, -10.8, 1.4, 0.04)]
    for i, (name, side, z, y, rot) in enumerate(spots):
        w, h = 0.48, 0.68

        def fn(U, V, w=w, h=h, i=i):
            x = (U - 0.5) * w; yy = (0.5 - V) * h
            curl = 0.03 * np.clip((U - 0.75) / 0.25, 0, 1) ** 2 * np.clip((V - 0.6) / 0.4, 0, 1) * (i % 2)
            bub = 0.004 * np.sin(U * 9 + i) * np.sin(V * 7)
            return np.stack([x, yy, 0.002 + curl + bub], -1)
        m = grid_surface(fn, 16, 20)
        m.uv = np.c_[m.uv[:, 0], m.uv[:, 1]].astype(np.float32)
        f = m.idx.reshape(-1, 3)
        if np.mean(m.n[:, 2]) < 0:
            m.idx = f[:, ::-1].reshape(-1); m = recompute_normals(m); m.uv = m.uv
        m = m.xf(wall_frame(side, z, y, proud=0.0) @ Rz(rot))
        out.append((name, m))
    return out


def sign():
    q = rounded_box((1.6, 0.3, 0.03), 0.01, seg=2)
    # uv on the front face only matters; planar map
    q.uv = np.c_[(q.p[:, 0] + 0.8) / 1.6, (0.15 - q.p[:, 1]) / 0.3].astype(np.float32)
    return q.xf(wall_frame(1, -0.9, 2.6, proud=0.03))


def shutters():
    """Open plank shutters beside some windows, faded paint."""
    out = []
    for side, z0, z1, y0, y1, col in ((1, -4.6, -3.6, 1.5, 3.0, [70, 100, 92]), (-1, 0.6, 1.5, 1.5, 2.9, [90, 70, 60]),
                                      (1, -8.6, -7.6, 4.4, 5.9, [70, 90, 110]), (-1, -10.9, -9.9, 1.5, 3.0, [100, 110, 80])):
        w = (z1 - z0) / 2; h = y1 - y0
        for zz, sg in ((z0 - 0.13 - w / 2, -1), (z1 + 0.13 + w / 2, 1)):
            planks = []
            for k in range(4):
                b = rounded_box((w / 4 - 0.006, h, 0.025), 0.004, seg=1).xf(T(-w / 2 + (k + 0.5) * w / 4, 0, 0))
                c = srgb(col) * rng.uniform(0.75, 1.05)
                planks.append(b.tint(c).setrough(0.7))
            for yy in (-h * 0.35, h * 0.35):
                planks.append(rounded_box((w, 0.08, 0.02), 0.004, seg=1).xf(T(0, yy, 0.02)).tint(srgb(col) * 0.8).setrough(0.7))
            m = merge(planks).xf(wall_frame(side, zz, (y0 + y1) / 2, proud=0.035) @ Ry(sg * 0.12 * side))
            out.append(m)
    return merge(out)


def wires():
    out = []
    for (y0, z0, y1, z1, sag) in ((6.1, -1.0, 5.9, -2.4, 0.5), (6.4, -5.0, 6.6, -4.1, 0.6), (5.6, -12.0, 5.8, -13.5, 0.45),
                                  (6.9, 2.0, 6.7, 0.8, 0.5)):
        a = np.array([-W, y0, z0]); b = np.array([W, y1, z1])
        pts = [a + (b - a) * t + np.array([0, -sag * 4 * t * (1 - t), 0]) for t in np.linspace(0, 1, 48)]
        out.append(tube(pts, 0.006, segs=8, caps=False))
        for e in (a, b):
            out.append(sphere(0.025, 12, 8).xf(T(*(e + np.array([-np.sign(e[0]) * 0.03, 0, 0])))))
    # a cable running along the left wall
    pts = [np.array([-W + 0.02, 4.2 + 0.05 * math.sin(t), t]) for t in np.linspace(SP.Z_NEAR, -14, 60)]
    out.append(tube(pts, 0.007, segs=8, caps=False))
    return merge(out).tint(srgb([25, 25, 25])).setrough(0.5)


def laundry_line2():
    ln = []; cl = []
    a = np.array([-W, 4.3, -11.0]); b = np.array([W, 4.45, -10.3])
    pts = [a + (b - a) * t + np.array([0, -0.28 * 4 * t * (1 - t), 0]) for t in np.linspace(0, 1, 40)]
    ln.append(tube(pts, 0.004, segs=8, caps=False))
    for t, w, h, col in ((0.15, 0.5, 0.7, [190, 185, 170]), (0.33, 0.35, 0.5, [150, 60, 55]), (0.5, 0.6, 0.45, [200, 195, 180]),
                         (0.68, 0.3, 0.55, [60, 80, 120]), (0.85, 0.42, 0.6, [210, 200, 160])):
        p = a + (b - a) * t + np.array([0, -0.28 * 4 * t * (1 - t), 0]); d = (b - a) / np.linalg.norm(b - a)
        nrm = np.cross(d, [0, 1, 0])

        def fn(U, V, p=p, w=w, h=h, d=d, nrm=nrm):
            x = (U - 0.5) * w; y = -V * h
            fold = 0.025 * np.sin(U * math.pi * 5) * (0.3 + V) + 0.04 * V * V
            return p + x[..., None] * d + y[..., None] * np.array([0, 1.0, 0]) + fold[..., None] * nrm
        c = grid_surface(fn, 24, 24)
        cl.append(c.tint(srgb(col)))
    return merge(ln), merge(cl)


def dustbin(c, tilt=0.0, seed=0):
    r = 0.24; h = 0.62
    prof = [(0.0, 0.0), (r * 0.94, 0.0), (r, 0.03)]
    for k in range(6):
        y = 0.08 + k * 0.09
        prof += [(r, y - 0.02), (r * 1.025, y), (r, y + 0.02)]
    prof += [(r, h - 0.02), (r * 1.03, h), (0.0, h)]
    body = revolve(prof, segs=48)
    lid = revolve([(0.0, h + 0.07), (0.1, h + 0.06), (0.22, h + 0.02), (r * 1.06, h), (r * 1.06, h - 0.02), (0.0, h - 0.02)], segs=48)
    knob = torus(0.04, 0.008, 24, 8).xf(T(0, h + 0.09, 0) @ Rx(math.pi / 2))
    hs = [torus(0.05, 0.008, 24, 8).xf(T(s * r * 1.04, h * 0.8, 0) @ Rz(math.pi / 2) @ Rx(math.pi / 2)) for s in (-1, 1)]
    m = merge([body, lid, knob] + hs)
    p = m.p.astype(np.float64)
    nz = N3.fbm(p * 6 + seed, 4)
    rust = np.clip(N3.fbm(p * 14 + seed * 3, 3) * 2 - 0.4 + (0.3 - p[:, 1]) * 1.5, 0, 1)
    base = srgb([120, 124, 122]) * (0.8 + 0.2 * nz[:, None])
    col = base * (1 - rust[:, None]) + srgb([96, 58, 34]) * rust[:, None]
    m.col = col.astype(np.float32); m.rough = (0.45 + 0.4 * rust).astype(np.float32)
    return m.xf(T(*c) @ Rz(tilt) @ Ry(seed))


def bicycle(c, yaw):
    """A black bicycle leaning on the wall."""
    parts = []
    R = 0.33
    for wx in (-0.52, 0.52):
        parts.append(torus(R, 0.018, 64, 12).xf(T(wx, R, 0) @ Rx(math.pi / 2)))      # tyre
        parts.append(torus(R - 0.025, 0.006, 64, 8).xf(T(wx, R, 0) @ Rx(math.pi / 2)))  # rim
        parts.append(sphere(0.03, 16, 8).xf(T(wx, R, 0)))
        for k in range(18):
            a = k * 2 * math.pi / 18
            parts.append(tube([[wx, R, 0.015 * (1 if k % 2 else -1)], [wx + math.cos(a) * (R - 0.03), R + math.sin(a) * (R - 0.03), 0]], 0.0015, segs=4, caps=False))
    seat = np.array([-0.12, 0.85, 0]); bb = np.array([0.0, 0.32, 0]); head = np.array([0.42, 0.88, 0])
    rear = np.array([-0.52, R, 0]); front = np.array([0.52, R, 0])
    for a, b in ((seat, bb), (bb, head - np.array([0.03, 0.08, 0])), (seat, head), (seat, rear), (bb, rear), (head, front)):
        parts.append(tube([a, b], 0.016, segs=12))
    parts.append(tube([head, head + np.array([0.0, 0.12, 0])], 0.014, segs=12))
    parts.append(tube([head + np.array([-0.08, 0.12, -0.25]), head + np.array([0.0, 0.14, 0.0]), head + np.array([-0.08, 0.12, 0.25])], 0.012, segs=10))
    parts.append(superellipsoid((0.12, 0.03, 0.07), e=0.5, segs=24, rings=12).xf(T(*(seat + np.array([0, 0.06, 0])))))
    parts.append(torus(0.09, 0.008, 32, 8).xf(T(*bb) @ Rx(math.pi / 2)))
    m = merge(parts).tint(srgb([22, 24, 26])).setrough(0.35)
    # lean against the wall
    return m.xf(T(*c) @ Ry(yaw) @ Rx(0.0) @ Rz(0.0) @ Rx(-0.16))


def flower_pots(side, z0, z1, ysill):
    pots = []; leaves = []; flowers = []
    xm = side * W
    for k, zz in enumerate(np.linspace(z0 + 0.15, z1 - 0.15, 3)):
        pot = revolve([(0.0, 0.0), (0.06, 0.0), (0.08, 0.14), (0.088, 0.145), (0.088, 0.16), (0.0, 0.16)], segs=32)
        x = xm - side * 0.08
        base = np.array([x, ysill + 0.0, zz])
        pots.append(pot.xf(T(*base)).tint(srgb([160, 82, 52]) * rng.uniform(0.8, 1.0)).setrough(0.8))
        for j in range(40):
            d = rng.normal(0, 1, 3); d[1] = abs(d[1]) * 1.4 + 0.3; d /= np.linalg.norm(d)
            pos = base + np.array([0, 0.17, 0]) + d * rng.uniform(0.03, 0.12)
            lf = sphere(1, 10, 6, scale=(0.025, 0.006, 0.014)).xf(T(*pos) @ Ry(rng.uniform(0, 6.3)) @ Rx(rng.uniform(-0.6, 0.6)))
            leaves.append(lf.tint(srgb([50, 90, 40]) * rng.uniform(0.6, 1.1)).setrough(0.5))
        if k != 1:
            for j in range(5):
                pos = base + np.array([rng.uniform(-0.05, 0.05), 0.24 + rng.uniform(0, 0.05), rng.uniform(-0.05, 0.05)])
                flowers.append(sphere(0.014, 12, 8).xf(T(*pos)).tint(srgb([190, 60, 70]) if k == 0 else srgb([220, 190, 80])).setrough(0.6))
    return merge(pots), merge(leaves + flowers)


def cat_bowl(c):
    bowl = revolve([(0.0, 0.0), (0.06, 0.0), (0.075, 0.035), (0.07, 0.04), (0.055, 0.008), (0.0, 0.008)], segs=40)
    milk = revolve([(0.0, 0.018), (0.062, 0.018), (0.0, 0.0181)], segs=40)
    return bowl.xf(T(*c)).tint(srgb([170, 60, 50])).setrough(0.3), milk.xf(T(*c)).tint(srgb([230, 228, 220])).setrough(0.15)


def weeds(tops):
    """Tufts of grass and weeds where cobbles meet the walls, plus moss cushions."""
    blades = []; moss = []
    for side in (-1, 1):
        for z in np.arange(SP.Z_NEAR - 0.3, -16, -0.23):
            if rng.random() < 0.45:
                continue
            x = side * (W - 0.09) - side * rng.uniform(0, 0.05)
            n = int(rng.integers(5, 12))
            for k in range(n):
                h = rng.uniform(0.04, 0.16); a = rng.uniform(0, 6.3); lean = rng.uniform(0.1, 0.6)
                b = np.array([x + rng.normal(0, 0.012), 0.012, z + rng.normal(0, 0.02)])
                d = np.array([math.cos(a) * lean, 1.0, math.sin(a) * lean]); d /= np.linalg.norm(d)
                pts = [b + d * h * t + np.array([0, -0.3 * h * t * t * lean, 0]) for t in np.linspace(0, 1, 6)]
                blades.append(tube(pts, 0.0018, segs=4, caps=False, radii=np.linspace(0.0022, 0.0004, 6)))
            if rng.random() < 0.5:
                mc = sphere(1, 16, 8, scale=(rng.uniform(0.04, 0.09), 0.018, rng.uniform(0.05, 0.12)))
                moss.append(mc.xf(T(side * (W - 0.03), 0.42, z)))   # on the plinth ledge
                mc2 = sphere(1, 16, 8, scale=(rng.uniform(0.03, 0.07), 0.012, rng.uniform(0.04, 0.09)))
                moss.append(mc2.xf(T(side * (W - 0.12), 0.015, z + 0.05)))
    # a few weeds between cobbles in the middle of the alley
    for k in range(40):
        x = rng.uniform(-1.4, 1.4); z = rng.uniform(-9, 2)
        for j in range(int(rng.integers(3, 7))):
            h = rng.uniform(0.02, 0.07); a = rng.uniform(0, 6.3)
            b = np.array([x + rng.normal(0, 0.006), 0.012, z + rng.normal(0, 0.006)])
            d = np.array([math.cos(a) * 0.4, 1.0, math.sin(a) * 0.4]); d /= np.linalg.norm(d)
            blades.append(tube([b + d * h * t for t in np.linspace(0, 1, 4)], 0.0015, segs=4, caps=False, radii=np.linspace(0.0018, 0.0004, 4)))
    bl = merge(blades)
    g = N3.fbm(bl.p * 3, 3)
    bl.col = (srgb([60, 85, 40])[None] * (0.6 + 0.5 * g[:, None]) + np.array([0.02, 0.01, 0]) * (1 - g[:, None])).astype(np.float32)
    bl.rough = np.full(len(bl.p), 0.6, np.float32)
    ms = merge(moss)
    ms.col = (srgb([58, 78, 34])[None] * (0.7 + 0.4 * N3.fbm(ms.p * 20, 3)[:, None])).astype(np.float32)
    ms.rough = np.full(len(ms.p), 0.9, np.float32)
    return bl, ms


def drainpipe2(x_side=1, z=-6.15, top=7.5):
    x = x_side * (W - 0.075)
    parts = [tube([[x, 0.15, z], [x, top, z]], 0.04, segs=24, caps=False)]
    parts.append(tube([[x, 0.25, z], [x, 0.12, z], [x - x_side * 0.12, 0.05, z]], 0.04, segs=24))
    for y in np.arange(0.9, top, 0.9):
        parts.append(torus(0.045, 0.006, 32, 8).xf(T(x, y, z)))
        parts.append(rounded_box((0.07, 0.03, 0.15), 0.006, seg=1).xf(T(x_side * (W - 0.035), y, z)))
    parts.append(tube([[x_side * (W - 0.1), top + 0.25, SP.Z_NEAR], [x_side * (W - 0.1), top + 0.25, SP.Z_FAR]], 0.055, segs=20))
    m = merge(parts)
    p = m.p.astype(np.float64)
    rust = np.clip(N3.fbm(p * 3, 3) * 1.5, 0, 1)
    m.col = (srgb([40, 48, 46]) * (1 - rust[:, None] * 0.6) + srgb([90, 50, 30]) * rust[:, None] * 0.6).astype(np.float32)
    m.rough = (0.4 + 0.3 * rust).astype(np.float32)
    return m


def far_street_detail():
    """The cross street beyond the alley: a facade with windows (two lit), a shop front, a lamp glow."""
    zf = SP.Z_FAR - 4.0
    parts = []; lit = []; glass = []
    for i, x in enumerate(np.arange(-5.5, 6.0, 1.3)):
        for j, y in enumerate((1.4, 3.6, 5.8)):
            win = box((0.7, 1.1, 0.05)).xf(T(x, y, zf + 0.03))
            if (i, j) in ((3, 1), (6, 0), (8, 2), (5, 0)):
                lit.append(win)
            else:
                glass.append(win)
    return merge(lit), merge(glass)


def lit_windows():
    """Two lived-in windows down the alley, curtains drawn, a warm dim glow."""
    out = []
    for side, z0, z1, y0, y1 in ((1, -13.0, -12.0, 1.5, 3.0), (-1, -10.9, -9.9, 4.4, 5.9)):
        xm = side * W
        m = quad([xm + side * 0.135, y0, z0], [xm + side * 0.135, y0, z1], [xm + side * 0.135, y1, z1], [xm + side * 0.135, y1, z0])
        if np.dot(m.n[0], [-side, 0, 0]) < 0:
            m.idx = m.idx.reshape(-1, 3)[:, ::-1].reshape(-1); m.n = -m.n
        out.append(m)
    return merge(out)


def ghost_sign_image(out):
    """Faded painted advertising lettering for a brick wall (alpha via opacity map)."""
    cached(out, ["ghost_c.png", "ghost_o.png"], ghost_maps)


def ghost_maps(path):
    Wd, Ht = 2048, 640
    im = Image.new("L", (Wd, Ht), 0)
    d = ImageDraw.Draw(im)
    t = "COAL & COKE"
    f = fit_font(d, t, "DejaVuSerif-Bold.ttf", 300, Wd - 120)
    d.text(((Wd - d.textlength(t, font=f)) / 2, 30), t, fill=255, font=f)
    t2 = "DELIVERED DAILY"
    f2 = fit_font(d, t2, "DejaVuSerif.ttf", 110, Wd - 120)
    d.text(((Wd - d.textlength(t2, font=f2)) / 2, 400), t2, fill=255, font=f2)
    d.rectangle([20, 20, Wd - 20, Ht - 20], outline=255, width=14)
    a = np.asarray(im).astype(np.float32) / 255
    wear = spectral(Wd, 1.6, seed=91, fmin=6)[:Ht, :Wd]
    flake = spectral(Wd, 0.7, seed=92, fmin=40)[:Ht, :Wd]
    op = a * np.clip(0.75 + 0.35 * wear, 0, 1) * (flake < 1.0)
    Image.fromarray(to_u8(op * 0.85)).save(path("ghost_o.png"))
    col = np.ones((Ht, Wd, 3)) * np.array([0.78, 0.74, 0.62]) * (0.85 + 0.1 * wear[..., None])
    Image.fromarray(to_u8(col)).save(path("ghost_c.png"))


def ghost_sign():
    q = quad([0, 0, 0], [3.2, 0, 0], [3.2, 1.0, 0], [0, 1.0, 0])
    q.uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)
    q = q.xf(T(-1.6, -0.5, 0))
    return q.xf(wall_frame(-1, -2.6, 5.2, proud=0.003))
