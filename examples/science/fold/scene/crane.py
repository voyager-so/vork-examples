"""The traditional crane as a sequence of flat-folded states (see flatfold.py).

Viewer looks down +z of the folded plane. The sheet starts with its back side towards the viewer, so the
coloured side ends up outside. Paper corners: N(0,1) E(1,0) S(0,-1) W(-1,0); after the mirror the image has E on the
left and W on the right.

Steps (labels are the state names):
  flat      the sheet
  valley1   valley fold in half along the E-W diagonal (N onto S)
  valley2   valley fold in half again (left onto right)
  squash1   squash the front flap into a square
  squash2   squash the back flap (preliminary base)
  petal1    petal fold the front
  petal2    petal fold the back (bird base)
  narrow    narrow the four leg edges to the centre line (front and back)
  reverse   inside reverse fold both legs up (neck and tail)
  head      inside reverse fold the head
  wings     the wings fold down (left flat here; the 3D pose spreads them)
"""

from __future__ import annotations

import math

import numpy as np

from flatfold import Sheet, line, side, apply

R2 = math.sqrt(2.0)
STOP = None


def paper_in(f, tri):
    """Facet's paper centroid inside triangle tri (paper coords)."""
    c = f.centroid_paper()
    a, b, d = (np.asarray(t, float) for t in tri)
    s1 = side(c, line(a, b))
    s2 = side(c, line(b, d))
    s3 = side(c, line(d, a))
    return (s1 > 0 and s2 > 0 and s3 > 0) or (s1 < 0 and s2 < 0 and s3 < 0)


O = (0.0, 0.0)
N, E, S, W = (0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)


def quad(name):
    return {"NE": (O, N, E), "SE": (O, S, E), "SW": (O, S, W), "NW": (O, N, W)}[name]


def build(verbose=False):
    mirror = np.diag([-1.0, 1.0, 1.0])
    sh = Sheet(initial_m=mirror)
    sh.snapshot("flat")

    # 1. valley fold N down onto S along Y=0 (moving side: left of the line from (1,0) to (-1,0) is Y>0)
    sh.fold(line((-1, 0), (1, 0)), [f.id for f in sh.alive()], "valley")
    sh.snapshot("valley1")

    # 2. valley fold the left half over to the right along X=0 (left of the line from (0,-1) to (0,1) is X<0)
    sh.fold(line((0, -1), (0, 1)), [f.id for f in sh.alive()], "valley")
    sh.snapshot("valley2")
    # stack now (bottom->top): SW, NW, NE, SE in the triangle O,(1,0),(0,-1)

    # 3. squash the front flap (layers SE top, NE below) -------------------------------------------------
    diag = line((0, 0), (0.5, -0.5))  # image line Y=-X, the midline O-M of each flap layer
    se = sh.select(lambda f: paper_in(f, quad("SE")))
    ne = sh.select(lambda f: paper_in(f, quad("NE")))
    se = sh.split(se, diag)
    ne = sh.split(ne, diag)
    # E-halves are on the side of the diag containing image (1,0)
    s_e = side(np.array([1.0, 0.0]), diag)
    se_e = [i for i in se if side(sh.facets[i].centroid(), diag) * s_e > 0]
    se_s = [i for i in se if i not in se_e]
    ne_e = [i for i in ne if side(sh.facets[i].centroid(), diag) * s_e > 0]
    ne_n = [i for i in ne if i not in ne_e]
    # the outer layer (SE) swings over to the left, the inner one (NE) stays: outsides stay red
    sh.reflect(ne_e, diag)
    sh.reflect(se_e + se_s, line((0, 0), (0, 1)))
    sh.reflect(se_e, line((0, 0), (-0.5, -0.5)))
    sh.set_z({**{i: 3 for i in se_s + ne_n}, **{i: 4 for i in se_e + ne_e}})
    sh.check()
    sh.snapshot("squash1")

    # 4. squash the back flap (layers SW bottom, NW above it) -------------------------------------------
    sw = sh.select(lambda f: paper_in(f, quad("SW")))
    nw = sh.select(lambda f: paper_in(f, quad("NW")))
    sw = sh.split(sw, diag)
    nw = sh.split(nw, diag)
    sw_w = [i for i in sw if side(sh.facets[i].centroid(), diag) * s_e > 0]
    sw_s = [i for i in sw if i not in sw_w]
    nw_w = [i for i in nw if side(sh.facets[i].centroid(), diag) * s_e > 0]
    nw_n = [i for i in nw if i not in nw_w]
    sh.reflect(nw_w, diag)
    sh.reflect(sw_w + sw_s, line((0, 0), (0, 1)))
    sh.reflect(sw_w, line((0, 0), (-0.5, -0.5)))
    sh.set_z({**{i: 0 for i in sw_s + nw_n}, **{i: -1 for i in sw_w + nw_w}})
    sh.check()
    sh.snapshot("squash2")

    # 5. petal fold, front -------------------------------------------------------------------------------
    h = -(1.0 - 1.0 / R2)  # height of the horizontal crease: kite creases from B at 22.5 deg meet Y=-|X| there
    q = -h
    B = np.array([0.0, -1.0])
    Q = np.array([q, h])
    P = np.array([-q, h])
    sh.petal = dict(B=B, P=P, Q=Q, h=h)
    petal(sh, B, P, Q, h, front=True)
    sh.snapshot("petal1")
    petal(sh, B, P, Q, h, front=False)
    sh.snapshot("petal2")

    # 6. narrow the legs: fold the lower edges B-Q / B-P onto the centre line, front (valley) then back (mountain)
    t = math.tan(math.radians(11.25))
    for front in (True, False):
        zs = [f.z for f in sh.alive()]
        for half in (1, -1):
            bis = line(B, (half * t * 2.0, 1.0))  # through B, 11.25 deg from vertical
            if side(np.array([half * 0.5, -0.5]), bis) < 0:
                bis = (bis[0], -bis[1])
            cand = sh.select(lambda f: (f.z >= 2.9 if front else f.z <= 0.1) and f.centroid()[0] * half > 0)
            sh.fold(bis, cand, "valley" if front else "mountain")
    sh.snapshot("narrow")

    # 7. inside reverse fold both legs up: neck (right, +X) and tail (left)
    for half, name in ((-1, "tail"), (1, "neck")):
        reverse_fold(sh, (0.0, NECK_A), -half * NECK_ANG, lambda f, half=half: f.centroid()[0] * half > -1e-9,
                     (0.0, -1.0))
        sh.snapshot(name)

    # 8. head: inside reverse fold the tip of the neck so it points forward and down
    head_fold(sh)
    sh.snapshot("head")

    # 9. wings fold down along the body line (flat here; the 3D pose spreads them)
    for front in (True, False):
        wl = line((-1, WING_Y), (1, WING_Y))  # left of this line is above it
        cand = sh.select(lambda f: (f.z >= 2.95 if front else f.z <= 0.05))
        moved = sh.fold(wl, cand, "valley" if front else "mountain")
    sh.snapshot("wings")
    return sh


WING_Y = 0.0
NECK_A = -0.33
NECK_ANG = 15.0
HEAD_LEN = 0.13
HEAD_ANG = 17.5


def reverse_fold(sh, a, ang_deg, pick, below_ref):
    """Inside reverse fold: the facets chosen by pick that lie on below_ref's side of the line through a (at ang_deg
    from +X) reflect across it and go inside, between the flap's front and back layers (layer band taken from the
    non-moving facets chosen by pick)."""
    ang = math.radians(ang_deg)
    d = np.array([math.cos(ang), math.sin(ang)])
    ln = (np.asarray(a, float), d)
    if side(np.asarray(below_ref, float), ln) < 0:
        ln = (ln[0], -d)
    cand = sh.select(lambda f: pick(f) and sh_min_side(f, ln) > 1e-9)
    parts = sh.split(cand, ln)
    moving = [i for i in parts if side(sh.facets[i].centroid(), ln) > 0]
    zone = [f for f in sh.alive() if pick(f) and f.id not in moving]
    zall = sorted(f.z for f in zone)
    zlo = max(z for z in zall if z < 1.5)  # front halves sit above z=1.5, back halves below (see the bases)
    zhi = min(z for z in zall if z > 1.5)
    mid = 0.5 * (zlo + zhi)
    zf = sorted({sh.facets[i].z for i in moving if sh.facets[i].z > mid})
    zb = sorted({sh.facets[i].z for i in moving if sh.facets[i].z < mid})
    sh.reflect(moving, ln)
    span = zhi - zlo
    for i in moving:
        f = sh.facets[i]
        if f.z > mid:  # front half: just behind the front base, order reversed
            k = zf.index(f.z)
            f.z = zhi - span * 0.45 * (k + 1) / (len(zf) + 1)
        else:
            k = len(zb) - 1 - zb.index(f.z)
            f.z = zlo + span * 0.45 * (k + 1) / (len(zb) + 1)
    sh.check()
    return moving


def sh_min_side(f, ln):
    return max(side(v, ln) for v in f.image())


def head_fold(sh):
    # neck tip: B reflected by the neck's reverse fold
    a = np.array([0.0, NECK_A])
    ang = math.radians(-NECK_ANG)
    d = np.array([math.cos(ang), math.sin(ang)])
    b = np.array([0.0, -1.0])
    p = a + np.dot(b - a, d) * d
    tip = 2 * p - b
    ndir = (tip - a) / np.linalg.norm(tip - a)
    sh.neck_tip = tip
    # crease across the neck HEAD_LEN from the tip, at HEAD_ANG from +X
    c = tip - ndir * HEAD_LEN
    neck = lambda f: f.centroid()[0] > 0.02 and 0.04 < f.z < 2.96
    reverse_fold(sh, c, HEAD_ANG, neck, tip + 0.01 * ndir)


def petal(sh, B, P, Q, h, front):
    sgn = 1 if front else -1
    zs = sorted({f.z for f in sh.alive()})
    zmid = 0.5 * (min(zs) + max(zs))
    # layers in the base: front flap (outer), inner layer below it; back mirrored
    outer = max(zs) if front else min(zs)
    def is_outer(f):
        return abs(f.z - outer) < 1e-9
    # inner layer = the inner flap layer adjacent to the outer flap: z 3 (front) or 0 (back)
    inner_z = 3 if front else 0
    def is_inner(f):
        return abs(f.z - inner_z) < 1e-9
    horiz = line((-1, h), (1, h))
    for half, K in ((1, Q), (-1, P)):
        corner = np.array([0.5 * half, -0.5])  # side corner of the base: inside the kite flap
        kite = line(B, K)
        if side(corner, kite) < 0:
            kite = line(K, B)  # orient so the kite flap is on the left
        on_half = lambda f, half=half: f.centroid()[0] * half > 1e-9
        # inner layer: kite part reflects across the kite crease
        inn = sh.select(lambda f: is_inner(f) and on_half(f))
        inn = sh.split(inn, kite)
        inn_k = [i for i in inn if side(sh.facets[i].centroid(), kite) > 0]
        sh.reflect(inn_k, kite)
        for i in inn_k:
            sh.facets[i].z = inner_z + 0.5 * sgn
        # outer flap: split by kite and horizontal crease
        out = sh.select(lambda f: is_outer(f) and on_half(f))
        out = sh.split(out, kite)
        out = sh.split(out, horiz)
        below = lambda i: sh.facets[i].centroid()[1] < h
        out_k = [i for i in out if below(i) and side(sh.facets[i].centroid(), kite) > 0]
        out_c = [i for i in out if below(i) and i not in out_k]
        sh.reflect(out_k, kite)
        sh.reflect(out_k + out_c, horiz)
        for i in out_k:
            sh.facets[i].z = outer + 1 * sgn
        for i in out_c:
            sh.facets[i].z = outer + 2 * sgn
    sh.check()


if __name__ == "__main__":
    import sys
    from draw import draw_states

    sh = build()
    draw_states(sh, sys.argv[1] if len(sys.argv) > 1 else "crane_states.png")
    print(len(sh.alive()), "facets")
