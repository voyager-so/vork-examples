"""Cut-paper silhouette vocabulary. Every function returns a shapely geometry in metres (x right, y up)."""
import math
import numpy as np
from shapely.geometry import Polygon, Point, LineString, box, MultiPolygon
from shapely.ops import unary_union
from shapely import affinity


def spruce(x, y0, h, w, rng, tiers=None, droop=0.25, trunk=0.06):
    """Spruce cut as stacked drooping skirts: each tier is a triangle whose tips sweep down past a concave hem,
    overlapping the tier below, so the tiers read at any size without slivers."""
    tiers = tiers or max(4, int(h / w * 2.2))
    parts = [box(x - w * trunk, y0 - 0.002, x + w * trunk, y0 + h * 0.2)]
    top = y0 + h
    span = h * 0.92
    step = span / tiers
    for i in range(tiers):
        f1 = (i + 1) / tiers
        ty = top - step * i * 0.97
        by = ty - step * 1.75
        hw = w * 0.5 * (0.2 + 0.8 * f1) * rng.uniform(0.94, 1.06)
        dip = step * droop * rng.uniform(0.8, 1.2)
        hem = by + (ty - by) * 0.22
        pts = [(x, ty), (x + hw * 0.5, ty - (ty - by) * 0.5), (x + hw, by - dip), (x + hw * 0.72, by + (ty - by) * 0.06),
               (x + hw * 0.4, hem), (x, hem + (ty - by) * 0.04), (x - hw * 0.4, hem), (x - hw * 0.72, by + (ty - by) * 0.06),
               (x - hw, by - dip), (x - hw * 0.5, ty - (ty - by) * 0.5)]
        parts.append(Polygon(pts).buffer(0))
    u = unary_union(parts)
    polys = u.geoms if hasattr(u, "geoms") else [u]
    return unary_union([Polygon(p.exterior) for p in polys])


def round_tree(x, y0, h, w, rng, lobes=7):
    """Deciduous tree: trunk with a fork and a cloud canopy of overlapping circles."""
    th = h * 0.42
    parts = [Polygon([(x - w * 0.05, y0 - 0.002), (x + w * 0.05, y0 - 0.002), (x + w * 0.03, y0 + th), (x - w * 0.03, y0 + th)])]
    cy = y0 + h - w * 0.45
    for i in range(lobes):
        a = rng.uniform(0, 2 * math.pi)
        r = w * rng.uniform(0.18, 0.3)
        d = rng.uniform(0, w * 0.22)
        parts.append(Point(x + d * math.cos(a), cy + d * math.sin(a) * 0.9).buffer(r, 24))
    parts.append(Point(x, cy).buffer(w * 0.32, 24))
    return unary_union(parts)


def branch_tree(x, y0, length, angle, width, rng, depth=7, spread=0.42, decay=0.72, lean=0.0):
    """Recursive bare branching (birch/oak); returns union of tapered segments."""
    segs = []

    def grow(px, py, ang, L, wd, d):
        n = 3
        pts = [(px, py)]
        a = ang
        for i in range(n):
            a += rng.normal(0, 0.12) + lean * 0.05
            px += math.cos(a) * L / n
            py += math.sin(a) * L / n
            pts.append((px, py))
        for i in range(n):
            (ax, ay), (bx, by) = pts[i], pts[i + 1]
            w0 = wd * (1 - 0.25 * i / n)
            w1 = wd * (1 - 0.25 * (i + 1) / n)
            dx, dy = bx - ax, by - ay
            ll = math.hypot(dx, dy) + 1e-12
            nx, ny = -dy / ll, dx / ll
            segs.append(Polygon([(ax + nx * w0 / 2, ay + ny * w0 / 2), (bx + nx * w1 / 2, by + ny * w1 / 2),
                                 (bx - nx * w1 / 2, by - ny * w1 / 2), (ax - nx * w0 / 2, ay - ny * w0 / 2)]))
            segs.append(Point(bx, by).buffer(w1 / 2, 8))
        if d == 0 or wd < 0.0009:
            return
        k = 2 if rng.random() < 0.8 else 3
        for j in range(k):
            s = (j - (k - 1) / 2) * spread * 2 / max(k - 1, 1) + rng.normal(0, 0.12)
            grow(px, py, a + s, L * rng.uniform(decay - 0.08, decay + 0.06), wd * 0.68, d - 1)

    grow(x, y0, angle, length, width, depth)
    return unary_union(segs)


def grass(x0, x1, y0, rng, h=0.03, density=900, lean=0.0):
    """Blades as thin curved triangles."""
    parts = []
    n = int((x1 - x0) * density)
    for i in range(n):
        x = rng.uniform(x0, x1)
        hh = h * rng.uniform(0.35, 1.0) ** 1.6
        w = rng.uniform(0.0012, 0.0026)
        b = rng.normal(lean, 0.25)
        tipx = x + b * hh * 0.6
        midx = x + b * hh * 0.18
        parts.append(Polygon([(x - w / 2, y0 - 0.002), (midx - w * 0.3, y0 + hh * 0.5), (tipx, y0 + hh),
                              (midx + w * 0.3, y0 + hh * 0.5), (x + w / 2, y0 - 0.002)]))
    return unary_union(parts)


def ridge(xs, ys, bottom):
    pts = [(xs[0], bottom)] + list(zip(xs, ys)) + [(xs[-1], bottom)]
    return Polygon(pts).buffer(0)


def noise1d(xs, rng, octaves=((0.3, 1.0), (0.12, 0.45), (0.05, 0.18), (0.02, 0.06))):
    """Sum of random sines at the given (wavelength m, amplitude) pairs."""
    y = np.zeros_like(xs)
    for wl, a in octaves:
        for k in range(2):
            ph = rng.uniform(0, 2 * math.pi)
            y += a * 0.5 * np.sin(2 * math.pi * xs / (wl * rng.uniform(0.85, 1.15)) + ph)
    return y


def house(x, y0, w, h, roof_h, rng, chimney=True, windows=2, door=True, rows=1, info=None):
    """Returns (solid, holes). Gabled house; windows are 4-pane cut-outs. info["chimney"] gets the chimney top."""
    body = box(x - w / 2, y0 - 0.004, x + w / 2, y0 + h)
    ov = w * 0.08
    roof = Polygon([(x - w / 2 - ov, y0 + h - 0.0015), (x + w / 2 + ov, y0 + h - 0.0015), (x, y0 + h + roof_h)])
    solid = [body, roof]
    if chimney:
        cx = x + w * rng.choice([-0.25, 0.27])
        solid.append(box(cx - w * 0.06, y0 + h + roof_h * 0.3, cx + w * 0.06, y0 + h + roof_h * 0.95))
        solid.append(box(cx - w * 0.08, y0 + h + roof_h * 0.95 - 0.0007, cx + w * 0.08, y0 + h + roof_h * 0.95))
        if info is not None:
            info["chimney"] = (cx, y0 + h + roof_h * 0.95)
    holes = []
    ww = min(w * 0.17, h * 0.3)
    wh = ww * 1.25
    xs = np.linspace(x - w / 2, x + w / 2, windows + 2)[1:-1]
    for r in range(rows):
        wy = y0 + h * (0.42 + 0.38 * r) if rows > 1 else y0 + h * 0.5
        for wx in xs:
            holes.append(window(wx, wy, ww, wh))
    # attic round window
    if roof_h > w * 0.35 and rng.random() < 0.7:
        holes.append([Point(x, y0 + h + roof_h * 0.38).buffer(ww * 0.32, 20)])
    return unary_union(solid), holes


def window(cx, cy, w, h, mullion=None):
    """Four panes separated by a cross mullion; returns a list of polygons (one group)."""
    m = mullion or max(w * 0.14, 0.0009)
    pw, ph = (w - m) / 2, (h - m) / 2
    out = []
    for i in (-1, 1):
        for j in (-1, 1):
            px = cx + i * (m / 2 + pw / 2)
            py = cy + j * (m / 2 + ph / 2)
            out.append(box(px - pw / 2, py - ph / 2, px + pw / 2, py + ph / 2))
    return out


def church(x, y0, w, h, rng):
    """Nave with a tall tower and spire; arched windows and a clock rose."""
    solid, holes = [], []
    nave = box(x - w / 2, y0 - 0.004, x + w / 2, y0 + h)
    solid.append(nave)
    solid.append(Polygon([(x - w / 2 - w * 0.05, y0 + h), (x + w / 2 + w * 0.05, y0 + h), (x + w * 0.1, y0 + h + h * 0.55), (x - w * 0.2, y0 + h + h * 0.55)]))
    tw = w * 0.36
    tx = x - w / 2 + tw * 0.4
    th = h * 2.5
    solid.append(box(tx - tw / 2, y0 - 0.004, tx + tw / 2, y0 + th))
    solid.append(box(tx - tw / 2 - 0.0012, y0 + th - 0.002, tx + tw / 2 + 0.0012, y0 + th + 0.0025))
    solid.append(Polygon([(tx - tw / 2, y0 + th + 0.002), (tx + tw / 2, y0 + th + 0.002), (tx, y0 + th + th * 0.72)]))
    solid.append(box(tx - 0.0004, y0 + th + th * 0.7, tx + 0.0004, y0 + th + th * 0.8))
    solid.append(box(tx - 0.0022, y0 + th + th * 0.765, tx + 0.0022, y0 + th + th * 0.773))
    # belfry arches
    aw = tw * 0.22
    for dx in (-tw * 0.2, tw * 0.2):
        holes.append([arch(tx + dx, y0 + th * 0.8, aw, aw * 2.2)])
    holes.append([Point(tx, y0 + th * 0.6).buffer(tw * 0.2, 28).difference(Point(tx, y0 + th * 0.6).buffer(tw * 0.13, 28)).union(Point(tx, y0 + th * 0.6).buffer(tw * 0.04, 12)).buffer(0)])
    for i in range(3):
        wx = x - w / 2 + tw + (w - tw) * (i + 0.6) / 3.3
        holes.append([arch(wx, y0 + h * 0.35, w * 0.08, h * 0.42)])
    return unary_union(solid), holes


def arch(cx, by, w, h):
    r = w / 2
    return unary_union([box(cx - r, by, cx + r, by + h - r), Point(cx, by + h - r).buffer(r, 24)])


def fence(x0, x1, y_of_x, h, spacing=0.012, post_w=0.0012):
    parts = []
    xs = np.arange(x0, x1, spacing)
    for x in xs:
        y = y_of_x(x)
        parts.append(box(x - post_w / 2, y - 0.004, x + post_w / 2, y + h))
    pts1 = [(x, y_of_x(x) + h * 0.75) for x in np.linspace(x0, x1, 60)]
    pts2 = [(x, y_of_x(x) + h * 0.35) for x in np.linspace(x0, x1, 60)]
    parts.append(LineString(pts1).buffer(0.0007, cap_style=2))
    parts.append(LineString(pts2).buffer(0.0007, cap_style=2))
    return unary_union(parts)
