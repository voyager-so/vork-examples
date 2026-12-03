"""The valley: eight cut-paper layers, front (0) to back (7). Each layer is one connected sheet (outer outline
plus cut-out holes), exactly as it would be cut from a single piece of card.

Composition (16:9 opening, 0.56 x 0.315 m): the eye enters along the stream under the foreground bridge, climbs
the meadow, and lands on the hilltop village right of centre; the church spire points at the sky. The sun sets
behind the far peaks on the right; the full moon rises opposite, upper left.
"""
import math
import numpy as np
from shapely.geometry import Polygon, Point, box, MultiPolygon, LineString
from shapely.ops import unary_union
from shapely import affinity
from pieces import mill_tower
from shapes import spruce, round_tree, branch_tree, grass, ridge, noise1d, house, church, fence, arch

OPEN_W, OPEN_H = 0.56, 0.315
X0, X1 = -0.355, 0.355        # sheet extent (hidden under the frame past the opening)
TOP = 0.215
BOT = -0.215
Z = [0.0, -0.021, -0.042, -0.063, -0.084, -0.105, -0.126, -0.150]
THICK = 0.0008
MILL_X, MILL_H = -0.118, 0.05
RAIL_Y = -0.1095      # the train's rail, behind the parapet and the embankment


def clean(g):
    g = g.buffer(0.00025, 6).buffer(-0.00025, 6)   # tiny fillets, like a blade turning a corner
    if isinstance(g, MultiPolygon):
        g = max(g.geoms, key=lambda p: p.area)
    return g.simplify(0.00012)


def sheet_clip(g):
    return g.intersection(box(X0, BOT, X1, TOP))


def star4(x, y, r, rot=0.0):
    """A four-point star cut: long north-south points, short east-west."""
    pts = []
    for i in range(8):
        a = rot + i * math.pi / 4
        rr = r * (1.0 if i % 4 == 0 else (0.7 if i % 2 == 0 else 0.16))
        pts.append((x + rr * math.sin(a), y + rr * math.cos(a)))
    return Polygon(pts)


def L7_sky(rng):
    sky = box(X0, BOT, X1, TOP)
    holes = []
    # pinhole stars, denser toward the zenith, kept clear of the moon's path; a few cut four-point stars
    pts = []
    while len(pts) < 55:
        x, y = rng.uniform(-0.27, 0.27), rng.uniform(0.0, 0.15)
        if rng.random() > ((y + 0.0) / 0.15) ** 0.8:
            continue
        if abs(x + 0.13) < 0.05 and y < 0.13:
            continue
        if any(math.hypot(x - a, y - b) < 0.012 for a, b in pts):
            continue
        pts.append((x, y))
    for i, (x, y) in enumerate(pts):
        if i < 6:
            holes.append(star4(x, y, rng.uniform(0.0035, 0.006), rng.uniform(-0.15, 0.15)))
        else:
            holes.append(Point(x, y).buffer(0.0006 + 0.0006 * rng.random() ** 2, 12))
    return sky.difference(unary_union(holes)), {}


def L6_mountains(rng):
    xs = np.linspace(X0, X1, 900)
    # two crowned peaks: a broad massif right of centre (the sun sets into its saddle) and a sharp peak left
    base = 0.005 + 0.035 * np.exp(-((xs - 0.20) / 0.07) ** 2) + 0.05 * np.exp(-((xs - 0.07) / 0.05) ** 2)
    base += 0.045 * np.exp(-((xs + 0.22) / 0.045) ** 2) + 0.02 * np.exp(-((xs + 0.05) / 0.08) ** 2)
    rid = np.abs(noise1d(xs, rng, ((0.06, 0.012), (0.025, 0.006), (0.01, 0.002))))
    ys = base - rid + 0.008
    ys -= 0.022 * np.exp(-((xs - MILL_X) / 0.035) ** 2)       # a saddle the moon rises through, behind the mill
    return ridge(xs, ys, BOT), {}


def L5_hills(rng):
    xs = np.linspace(X0, X1, 700)
    ys = -0.03 + noise1d(xs, rng, ((0.35, 0.03), (0.15, 0.012), (0.05, 0.003))) + 0.012 * np.cos(xs * 9)
    g = ridge(xs, ys, BOT)
    trees = []
    for x in np.arange(X0, X1, 0.0055):
        if rng.random() < 0.55:
            y = np.interp(x, xs, ys)
            trees.append(spruce(x + rng.normal(0, 0.001), y - 0.001, rng.uniform(0.007, 0.013), rng.uniform(0.004, 0.006), rng, tiers=4))
    return unary_union([g] + trees), {}


def L4_forest(rng):
    xs = np.linspace(X0, X1, 700)
    ys = -0.07 + noise1d(xs, rng, ((0.4, 0.025), (0.12, 0.01))) - 0.02 * np.exp(-((xs - 0.08) / 0.1) ** 2)
    ys += 0.016 * np.exp(-((xs - MILL_X) / 0.03) ** 2)        # the mill's knoll
    g = ridge(xs, ys, BOT)
    trees = []
    x = X0
    while x < X1:
        y = np.interp(x, xs, ys)
        h = rng.uniform(0.028, 0.05) * (0.75 if abs(x - 0.08) < 0.08 else 1.0)
        trees.append(spruce(x, y - 0.002, h, h * rng.uniform(0.32, 0.4), rng))
        x += h * rng.uniform(0.18, 0.32)
    # the windmill stands on a clearing on the left shoulder; its sails are a separate piece on a pin
    mx = MILL_X
    trees = [t for t in trees if abs(t.centroid.x - mx) > 0.016]
    my = float(np.interp(mx, xs, ys)) - 0.002
    tower, holes, hub = mill_tower(mx, my, MILL_H, 0.016)
    g = unary_union([g, tower] + trees).difference(unary_union(holes))
    return g, {"hub": hub}


def L3_village(rng):
    """The focal sheet: a hill crowned with a village and church; windows cut through."""
    xs = np.linspace(X0, X1, 700)
    hill = -0.06 + 0.035 * np.exp(-((xs - 0.085) / 0.13) ** 2) + noise1d(xs, rng, ((0.2, 0.006), (0.07, 0.002)))
    hill = np.where(xs < -0.08, hill - 0.03 * np.clip((-0.08 - xs) / 0.15, 0, 1), hill)
    y_of = lambda x: float(np.interp(x, xs, hill))
    solid = [ridge(xs, hill, BOT)]
    holes = []
    # houses: (x, width, height, roof, windows, rows); sized down away from the church to read as a cluster
    spec = [(-0.035, 0.022, 0.016, 0.012, 1, 1), (-0.012, 0.026, 0.02, 0.014, 2, 1), (0.015, 0.03, 0.026, 0.017, 2, 2),
            (0.124, 0.028, 0.024, 0.016, 2, 2), (0.153, 0.024, 0.018, 0.013, 1, 1), (0.178, 0.02, 0.015, 0.011, 1, 1),
            (0.2, 0.018, 0.012, 0.01, 1, 1)]
    groups, chimneys = [], []
    for (x, w, h, rh, nw, rows) in spec:
        info = {}
        s, hs = house(x, y_of(x) - 0.003, w, h, rh, rng, windows=nw, rows=rows, info=info)
        solid.append(s)
        groups.append(hs)
        chimneys.append(info.get("chimney"))
    cx = 0.075
    s, hs = church(cx, y_of(cx) - 0.003, 0.05, 0.026, rng)
    solid.append(s)
    groups.append(hs)
    # round trees tucked between the houses
    for x in (0.042, 0.1, 0.235, -0.06):
        solid.append(round_tree(x, y_of(x) - 0.002, rng.uniform(0.022, 0.03), rng.uniform(0.016, 0.02), rng))
    g = unary_union(solid)
    all_holes = []
    lit = []
    for gi, grp in enumerate(groups):
        for hole_set in grp:
            u = unary_union(hole_set)
            all_holes.append(u)
            lit.append((gi, u.bounds))
    g = g.difference(unary_union(all_holes))
    return g, {"windows": lit, "chimneys": chimneys}


def L2_meadow(rng):
    """Meadow rising from the left with a fence and two oaks; dips right so the village shows."""
    xs = np.linspace(X0, X1, 700)
    ys = -0.085 + 0.04 * np.clip((0.02 - xs) / 0.3, 0, 1) ** 1.3 + noise1d(xs, rng, ((0.25, 0.008), (0.08, 0.003)))
    ys = ys - 0.018 * np.exp(-((xs - 0.09) / 0.09) ** 2)
    g = [ridge(xs, ys, BOT)]
    y_of = lambda x: float(np.interp(x, xs, ys))
    g.append(fence(-0.29, -0.06, lambda x: y_of(x) - 0.001, 0.01, spacing=0.011))
    g.append(round_tree(-0.17, y_of(-0.17) - 0.002, 0.07, 0.05, rng, lobes=10))
    g.append(round_tree(-0.215, y_of(-0.215) - 0.002, 0.045, 0.034, rng, lobes=8))
    g.append(spruce(0.26, y_of(0.26) - 0.002, 0.075, 0.03, rng))
    g.append(spruce(0.235, y_of(0.235) - 0.002, 0.05, 0.022, rng))
    tufts = [grass(x - 0.012, x + 0.012, y_of(x) - 0.001, rng, h=0.008, density=500) for x in np.arange(-0.3, 0.3, 0.06)]
    return unary_union(g + tufts), {}


def L1_bridge(rng):
    """Stream bank with a three-arch stone bridge; light pours through the arches."""
    xs = np.linspace(X0, X1, 600)
    ys = -0.128 + noise1d(xs, rng, ((0.3, 0.008), (0.1, 0.003))) + 0.02 * np.clip((xs - 0.12) / 0.2, 0, 1)
    g = [ridge(xs, ys, BOT)]
    deck = -0.112
    bx0, bx1 = -0.13, 0.11
    # railway embankments: a low stone wall with a coping, level with the parapet, either side of the bridge
    emb_top = RAIL_Y + 0.0012
    g.append(box(X0, -0.16, bx0 - 0.004, emb_top))
    g.append(box(bx1 - 0.001, -0.16, X1, emb_top))
    g.append(box(X0, emb_top - 0.0009, bx0 - 0.003, emb_top + 0.0006))
    g.append(box(bx1 + 0.005, emb_top - 0.0009, X1, emb_top + 0.0006))
    g.append(box(bx0, -0.16, bx1, deck))
    g.append(Polygon([(bx0 - 0.03, -0.14), (bx0, deck), (bx0, -0.14)]))
    # parapet with a coping line
    g.append(box(bx0 - 0.005, deck, bx1 + 0.005, deck + 0.0055))
    holes = []
    span = (bx1 - bx0) / 3
    for i in range(3):
        cx = bx0 + span * (i + 0.5)
        holes.append(arch(cx, -0.2, span * 0.72, 0.2 + deck - 0.011))
    # a lamp post on the bridge
    g.append(box(-0.012, deck, -0.0105, deck + 0.026))
    g.append(Polygon([(-0.0145, deck + 0.026), (-0.008, deck + 0.026), (-0.0095, deck + 0.033), (-0.013, deck + 0.033)]))
    g.append(Polygon([(-0.016, deck + 0.033), (-0.0065, deck + 0.033), (-0.01125, deck + 0.0365)]))
    reeds = grass(X0, X1, -0.14, rng, h=0.022, density=700, lean=0.15)
    tufts = [grass(a, b, RAIL_Y + 0.0012, rng, h=0.006, density=260, lean=-0.2) for a, b in ((X0, bx0 - 0.012), (bx1 + 0.012, X1))]
    shape = unary_union(g + [reeds] + tufts).difference(unary_union(holes))
    lamp = Polygon([(-0.0138, deck + 0.0265), (-0.0087, deck + 0.0265), (-0.0099, deck + 0.0325), (-0.0127, deck + 0.0325)])
    shape = shape.difference(lamp.buffer(-0.0006))
    return shape, {"lamp": lamp.buffer(-0.0006).bounds}


def L0_frame(rng):
    """Foreground: a tall spruce on the left, a bare birch leaning in from the right, grasses along the sill."""
    g = [box(X0, BOT, X1, -0.165)]
    g.append(grass(X0, X1, -0.166, rng, h=0.026, density=380, lean=0.05))
    g.append(spruce(-0.222, -0.17, 0.315, 0.112, rng, tiers=11, droop=0.4))
    # a mat border hidden under the frame lip holds a twig that hangs into the top-right corner
    g.append(box(X0, BOT, X1, TOP).difference(box(-OPEN_W / 2 - 0.004, -0.3, OPEN_W / 2 + 0.004, OPEN_H / 2 + 0.004)))
    g.append(spruce(0.268, -0.17, 0.16, 0.06, rng, tiers=8, droop=0.45))
    # bulrushes in front of the stream, cut with the front card so they stand dark against the water in the arches
    rushes = []
    for x in (-0.112, -0.104, -0.068, -0.031, -0.026, 0.012, 0.048, 0.054, 0.093):
        top = -0.131 + rng.uniform(-0.004, 0.004)
        lean = rng.uniform(-0.04, 0.04)
        rushes.append(Polygon([(x - 0.0004, -0.17), (x + 0.0004, -0.17), (x + lean * 0.04 + 0.00025, top + 0.003), (x + lean * 0.04 - 0.00025, top + 0.003)]))
        hx = x + lean * 0.035
        rushes.append(affinity.scale(Point(hx, top - 0.001).buffer(1, 16), 0.0011, 0.0035))
        rushes.append(box(hx - 0.0002, top + 0.002, hx + 0.0002, top + 0.0055))
    g += rushes
    u = unary_union(g)
    u = max(u.geoms, key=lambda p: p.area) if hasattr(u, "geoms") else u
    # fill the slivers trapped between the two overlapping spruces; keep every other opening
    keep = [r for r in u.interiors if not (Polygon(r).area < 3e-4 and Polygon(r).centroid.x < -0.15)]
    return Polygon(u.exterior, keep), {}


BUILDERS = [L0_frame, L1_bridge, L2_meadow, L3_village, L4_forest, L5_hills, L6_mountains, L7_sky]


def build_all(seed=3):
    out = []
    for i, f in enumerate(BUILDERS):
        rng = np.random.default_rng(seed * 100 + i)
        g, meta = f(rng)
        g = clean(sheet_clip(g))
        out.append((g, meta))
    return out


# ------------------------------------------------------------------------------------------------- the stream
Z_STREAM = -0.034          # between the bridge (Z[1]) and the meadow (Z[2])
WATER_TOP = -0.1365
GLINT_X, GLINT_HUB = -0.09, -0.215   # moon path under the left arch; the glint wheel's hub, hidden under the frame


def lens(x, y, length, t):
    """A ripple slit: a thin horizontal lens."""
    return affinity.translate(affinity.scale(Point(0, 0).buffer(1, 20), length / 2, t / 2), x, y)


def stream_sheet(rng):
    """The stream under the bridge: one white sheet with a softly rippled top, ripple slits cut across it and a
    column of shorter slits under the left arch where the moon's path lies. A glow card behind it lights it."""
    xs = np.linspace(X0, X1, 500)
    ys = WATER_TOP + noise1d(xs, rng, ((0.08, 0.0008), (0.03, 0.0004)))
    g = ridge(xs, ys, BOT)
    slits = []
    # the moon path: rows of short slits, longer and closer together near the viewer (the bottom)
    y = -0.1555
    row = 0
    while y < WATER_TOP - 0.0022:
        f = (y + 0.1555) / (WATER_TOP + 0.1555)          # 0 near, 1 far
        half = 0.017 * (1 - 0.55 * f)
        x = GLINT_X - half + rng.uniform(0, 0.003)
        while x < GLINT_X + half:
            ln = rng.uniform(0.003, 0.008) * (1 - 0.5 * f)
            slits.append(lens(x + ln / 2, y + rng.uniform(-0.0003, 0.0003), ln, 0.00085 * (1 - 0.35 * f)))
            x += ln + rng.uniform(0.0012, 0.003)
        y += 0.0021 * (1 - 0.4 * f)
        row += 1
    # scattered ripple slits across the rest of the water
    pts = 0
    while pts < 46:
        x, y = rng.uniform(-0.14, 0.12), rng.uniform(-0.1565, WATER_TOP - 0.0025)
        if abs(x - GLINT_X) < 0.022:
            continue
        f = (y + 0.1555) / (WATER_TOP + 0.1555)
        ln = rng.uniform(0.004, 0.013) * (1 - 0.5 * f)
        c = lens(x, y, ln, 0.0007 * (1 - 0.3 * f))
        if any(c.distance(o) < 0.0012 for o in slits):
            continue
        slits.append(c)
        pts += 1
    return g.difference(unary_union(slits)), {"glint": [GLINT_X, -0.1555, WATER_TOP]}
