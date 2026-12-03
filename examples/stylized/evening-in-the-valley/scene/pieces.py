"""Moving cut-paper pieces. Each returns (shapely geometry in the piece's own frame, extra) where the origin is the
piece's pin: the point it rotates about, or the point that slides along its slot.

Every piece is cut from one card, like the sheets, and moves the way paper can: on a pin (windmill sails, bird
wings, the twig and its lantern), in a slot (the train, clouds), or on a wire (birds, smoke puffs).
"""
import math
import numpy as np
from shapely.geometry import Polygon, Point, LineString, box
from shapely.ops import unary_union
from shapely import affinity
from shapes import arch, branch_tree


def _u(parts):
    return unary_union(parts).buffer(0.00015, 6).buffer(-0.00015, 6)


# ------------------------------------------------------------------------------------------------- windmill
def mill_sails(r=0.03, rng=None):
    """Four lattice sails on a hub. Origin = the hub pin."""
    parts = [Point(0, 0).buffer(r * 0.11, 32)]
    holes = [Point(0, 0).buffer(r * 0.035, 16)]        # the pin hole
    for i in range(4):
        a = math.radians(12 + 90 * i)
        ca, sa = math.cos(a), math.sin(a)
        rot = lambda x, y: (x * ca - y * sa, x * sa + y * ca)
        # stock (the arm) runs the full length; the sail frame hangs on its trailing side
        stock = [rot(r * 0.05, -r * 0.022), rot(r * 1.02, -r * 0.014), rot(r * 1.02, r * 0.014), rot(r * 0.05, r * 0.022)]
        parts.append(Polygon(stock))
        x0, x1, w = r * 0.24, r * 0.98, r * 0.22
        frame = Polygon([rot(x0, r * 0.01), rot(x1, r * 0.01), rot(x1, w), rot(x0, w * 0.86)])
        parts.append(frame)
        # lattice: open panes in the frame (bars across and one along)
        n = 6
        for j in range(n):
            u0 = x0 + (x1 - x0) * (j + 0.14) / n
            u1 = x0 + (x1 - x0) * (j + 0.86) / n
            for (v0, v1) in ((r * 0.03, r * 0.115), (r * 0.135, w * 0.93 - r * 0.005)):
                vv1 = v1 * (0.86 + 0.14 * (u0 - x0) / (x1 - x0)) if v1 > r * 0.12 else v1
                holes.append(Polygon([rot(u0, v0), rot(u1, v0), rot(u1, vv1), rot(u0, vv1)]))
    return _u(parts).difference(unary_union(holes)), {}


def mill_tower(x, y0, h, w):
    """Tower body for the sheet (solid, holes): tapered with a cap, a door and a window. Returns hub point too."""
    body = Polygon([(x - w / 2, y0 - 0.004), (x + w / 2, y0 - 0.004), (x + w * 0.33, y0 + h), (x - w * 0.33, y0 + h)])
    cap = unary_union([Point(x, y0 + h).buffer(w * 0.36, 32).intersection(box(x - w, y0 + h, x + w, y0 + h + w)),
                       box(x - w * 0.4, y0 + h - 0.0012, x + w * 0.4, y0 + h + 0.0004)])
    gallery = box(x - w * 0.52, y0 + h * 0.42, x + w * 0.52, y0 + h * 0.42 + 0.0011)
    rails = [box(xx - 0.00035, y0 + h * 0.42, xx + 0.00035, y0 + h * 0.42 + 0.0045) for xx in np.linspace(x - w * 0.5, x + w * 0.5, 7)]
    rail_top = box(x - w * 0.52, y0 + h * 0.42 + 0.004, x + w * 0.52, y0 + h * 0.42 + 0.0048)
    solid = unary_union([body, cap, gallery, rail_top] + rails)
    holes = [arch(x, y0 - 0.001, w * 0.22, w * 0.42), arch(x, y0 + h * 0.62, w * 0.16, w * 0.26)]
    hub = (x, y0 + h + w * 0.2)
    return solid, holes, hub


# ------------------------------------------------------------------------------------------------- train
def train():
    """A small steam train: locomotive, tender and two carriages. Origin = rail level under the front buffer.
    Returns (shape, {"windows": [(x0, y0, x1, y1) per carriage], "funnel": (x, y)}). Runs left to right."""
    parts, holes, wins = [], [], []
    rail = 0.0
    wb = 0.0035                     # wheel radius
    base = rail + wb * 1.15         # underframe
    # locomotive (front at x=0, running toward +x)
    L = 0.05
    parts.append(box(-L, base, -0.002, base + 0.0028))                        # footplate
    parts.append(box(-0.04, base + 0.0028, -0.008, base + 0.0115))            # boiler
    parts.append(Point(-0.008, base + 0.007).buffer(0.0045, 24).intersection(box(-0.008, 0, 0.0, 1)))  # smokebox front
    parts.append(Polygon([(-0.0145, base + 0.0115), (-0.0095, base + 0.0115), (-0.0085, base + 0.0215), (-0.0158, base + 0.0215)]))  # funnel
    parts.append(box(-0.0168, base + 0.0205, -0.0075, base + 0.0228))          # funnel lip
    parts.append(Point(-0.024, base + 0.0115).buffer(0.0028, 20).intersection(box(-1, base + 0.0115, 1, 1)))  # dome
    parts.append(box(-0.05, base + 0.0028, -0.036, base + 0.02))               # cab
    parts.append(box(-0.0525, base + 0.0195, -0.0335, base + 0.0218))          # cab roof
    parts.append(Polygon([(0.0, base - 0.0005), (0.0045, rail + 0.0004), (0.0, rail + 0.0004)]))       # cowcatcher
    holes.append(box(-0.0465, base + 0.01, -0.0395, base + 0.0165))           # cab window
    wins.append((-0.0465, base + 0.01, -0.0395, base + 0.0165))
    for wx in (-0.006, -0.017, -0.03, -0.043):                                # wheels (solid discs, spokes cut)
        r = wb * (1.35 if wx in (-0.017, -0.03) else 1.0)
        parts.append(Point(wx, rail + r).buffer(r, 24))
        for k in range(4):
            a = k * math.pi / 2 + 0.3
            holes.append(Point(wx + r * 0.55 * math.cos(a), rail + r + r * 0.55 * math.sin(a)).buffer(r * 0.22, 10))
    parts.append(box(-0.045, rail + wb * 1.3 - 0.0005, -0.004, rail + wb * 1.3 + 0.0005))  # coupling rod
    # tender
    x = -0.054
    parts.append(box(x - 0.026, base, x, base + 0.012))
    parts.append(box(x - 0.025, base + 0.012, x - 0.001, base + 0.0145))
    for wx in (x - 0.006, x - 0.02):
        parts.append(Point(wx, rail + wb).buffer(wb, 20))
    parts.append(box(x, base + 0.003, x + 0.004, base + 0.0045))
    # carriages
    x -= 0.03
    for c in range(2):
        cl = 0.046
        x0, x1 = x - cl, x
        body = box(x0, base, x1, base + 0.0165)
        roof = Polygon([(x0 - 0.001, base + 0.0165), (x1 + 0.001, base + 0.0165), (x1 - 0.002, base + 0.0205), (x0 + 0.002, base + 0.0205)])
        parts += [body, roof]
        for wx in (x0 + 0.007, x0 + 0.014, x1 - 0.014, x1 - 0.007):
            parts.append(Point(wx, rail + wb).buffer(wb * 0.9, 20))
        for k in range(5):
            cx = x0 + 0.005 + k * (cl - 0.01) / 4
            holes.append(box(cx - 0.0026, base + 0.0075, cx + 0.0026, base + 0.0135))
            holes.append(box(cx - 0.0026, base + 0.0075, cx + 0.0026, base + 0.0135))
        wins.append((x0 + 0.0024, base + 0.0075, x1 - 0.0024, base + 0.0135))
        parts.append(box(x0 - 0.004, base + 0.003, x0, base + 0.0045))       # coupling
        x = x0 - 0.004
    parts.append(box(x + 0.004, base - 0.0004, 0.0, base + 0.0012))          # running board: one card
    shape = _u(parts).difference(unary_union(holes))
    return shape, {"windows": wins, "funnel": (-0.012, base + 0.0228), "length": -x}


# ------------------------------------------------------------------------------------------------- birds
def bird_body(s=1.0):
    """Side-on swallow flying toward -x (left): a slim body, a small head and a deeply forked tail with long
    streamers. Origin = the shoulder pin."""
    body = Polygon([(-0.0052, 0.0006), (-0.0035, 0.0012), (0.0, 0.0011), (0.0035, 0.0006), (0.006, 0.0002),
                    (0.006, -0.0004), (0.0035, -0.0008), (0.0, -0.0011), (-0.0035, -0.0009), (-0.0052, -0.0002)])
    head = Point(-0.0056, 0.0003).buffer(0.00115, 20)
    beak = Polygon([(-0.0066, 0.0006), (-0.0079, 0.0002), (-0.0066, -0.0001)])
    # fork: an upper and a lower streamer, the lower one a little longer
    tail = Polygon([(0.0055, 0.0003), (0.0105, 0.0012), (0.0158, 0.0028), (0.0108, 0.0004), (0.0098, -0.0002),
                    (0.0165, -0.0026), (0.0108, -0.0012), (0.0055, -0.0005)])
    return affinity.scale(_u([body, head, beak, tail]), s, s, origin=(0, 0))


def bird_wing(s=1.0):
    """One long, narrow scythe wing swept back from the shoulder pin at the origin (rotate it to flap)."""
    lead = [(-0.0012, 0.0002), (-0.0016, 0.003), (-0.001, 0.0065), (0.0008, 0.0105), (0.0038, 0.0142), (0.0072, 0.0168)]
    trail = [(0.0052, 0.0145), (0.0028, 0.0112), (0.0018, 0.0078), (0.0016, 0.0045), (0.0017, 0.0018), (0.0012, -0.0002)]
    return affinity.scale(Polygon(lead + trail).buffer(0), s, s, origin=(0, 0))


def glint_wheel(r0, r1, rng, n=150):
    """The moon glint behind the stream: a wheel of radial flecks of light that turns behind the ripple slits.
    Flecks start on a hub ring (hidden under the frame) and end at varied radii, so the far (upper) slits catch
    fewer of them. Origin = the hub."""
    parts = [Point(0, 0).buffer(r0, 96).difference(Point(0, 0).buffer(r0 - 0.003, 96))]
    for k in range(n):
        a = 2 * math.pi * (k + rng.uniform(-0.3, 0.3)) / n
        tip = r0 + (r1 - r0) * rng.uniform(0.25, 1.0) ** 0.7
        w = rng.uniform(0.0008, 0.0016)
        slant = rng.uniform(-0.12, 0.12)
        ca, sa = math.cos(a), math.sin(a)
        cb, sb = math.cos(a + slant), math.sin(a + slant)
        r_in = r0 - 0.001
        pts = [(r_in * ca - w / 2 * sa, r_in * sa + w / 2 * ca), (tip * cb - w / 3 * sb, tip * sb + w / 3 * cb),
               (tip * cb + w / 3 * sb, tip * sb - w / 3 * cb), (r_in * ca + w / 2 * sa, r_in * sa - w / 2 * ca)]
        parts.append(Polygon(pts))
    return _u(parts), {}


# ------------------------------------------------------------------------------------------------- smoke and clouds
def puff(r, rng, lobes=5):
    """A cut-paper smoke puff: a cluster of circles with a curl cut into it. Origin = centre."""
    parts = [Point(0, 0).buffer(r * 0.7, 32)]
    for i in range(lobes):
        a = 2 * math.pi * i / lobes + rng.uniform(-0.3, 0.3)
        d = r * rng.uniform(0.35, 0.5)
        parts.append(Point(d * math.cos(a), d * math.sin(a) * 0.8).buffer(r * rng.uniform(0.38, 0.5), 28))
    return unary_union(parts).buffer(0), {}


def cloud(w, h, rng):
    """A long evening cloud: a flat bottom and a lumpy top. Origin = centre."""
    parts = [box(-w / 2, -h * 0.25, w / 2, h * 0.05)]
    x = -w / 2
    while x < w / 2:
        r = h * rng.uniform(0.28, 0.55) * (1 - 0.6 * (abs(x) / (w / 2)) ** 2)
        parts.append(Point(x, -h * 0.05 + r * 0.6).buffer(r, 28))
        x += r * rng.uniform(0.9, 1.4)
    g = unary_union(parts).intersection(box(-w, -h * 0.25, w, h))
    # taper both ends into wisps
    tip_l = Polygon([(-w / 2 - w * 0.12, -h * 0.2), (-w / 2, -h * 0.25), (-w / 2, h * 0.02)])
    tip_r = Polygon([(w / 2 + w * 0.1, -h * 0.22), (w / 2, -h * 0.25), (w / 2, h * 0.05)])
    return _u([g, tip_l, tip_r]), {}


# ------------------------------------------------------------------------------------------------- twig and lantern
def twig():
    """The bare twig that hangs into the top-right corner, its own piece pinned at the mat edge.
    Origin = the pin. Returns (shape, {"hook": (x, y)}) where the lantern hangs."""
    rng = np.random.default_rng(41)
    g = branch_tree(0.0, 0.0, 0.075, math.radians(196), 0.0062, rng, depth=6, spread=0.5, decay=0.72, lean=-0.3)
    # a short stub back into the mat so the pin sits in card, not in the air
    g = unary_union([g, box(-0.002, -0.0035, 0.03, 0.0035)])
    return g, {}


def lantern():
    """A little paper lantern on a thread. Origin = the top of the thread (its pin on the twig).
    Returns (shape, {"glow": (x0, y0, x1, y1)})."""
    th = 0.026
    parts = [box(-0.0003, -th, 0.0003, 0.0005)]                                    # thread
    top = -th
    parts.append(Polygon([(-0.0045, top - 0.003), (0.0045, top - 0.003), (0.0015, top), (-0.0015, top)]))  # cap
    parts.append(box(-0.001, top - 0.0005, 0.001, top + 0.0012))                    # ring
    body = box(-0.0052, top - 0.0175, 0.0052, top - 0.003)
    parts.append(body)
    parts.append(Polygon([(-0.0042, top - 0.0175), (0.0042, top - 0.0175), (0.0016, top - 0.0205), (-0.0016, top - 0.0205)]))  # base
    parts.append(Point(0, top - 0.0215).buffer(0.0009, 12))
    holes = []
    for cx in (-0.0026, 0.0026):
        holes.append(box(cx - 0.0016, top - 0.0158, cx + 0.0016, top - 0.0047))
    g = _u(parts).difference(unary_union(holes))
    return g, {"glow": (-0.0045, top - 0.0165, 0.0045, top - 0.0038)}
