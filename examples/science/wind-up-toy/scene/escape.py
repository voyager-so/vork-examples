"""The escapement, solved instead of posed: the anchor's angle is driven (it is the pendulum's), and the escape wheel,
always pushed clockwise by the train, turns as far as the pallets let it. Each sub-step the wheel advances toward its
free-running angle and stops at first contact; if the anchor's own motion presses a pallet into a tooth, the wheel is
pushed back (recoil). So locks, slides on the impulse faces and drops come out of the geometry, and nothing passes
through anything by construction.

2D in the plate plane (mm); the wheel and the pallets are prisms in Z, so the plane check is the whole check.
"""
import math
import numpy as np
import movement as MV

K_WHEEL = 15 * 96
PALLET_DEPTH = 0.3
AMP = 0.12


class Escapement:
    def __init__(self, mv=None, p0=PALLET_DEPTH, length=2.2, width=0.95, bevel=0.45):
        self.mv = mv or MV.Movement()
        mv = self.mv
        self.Ce = mv.C["escape"]
        # pallets in the anchor frame (pivot at the origin): blocks along the wheel's radius whose inner ends reach p0
        # inside the tooth tips at rest, the inner end bevelled (the impulse face). The pivot sits where the lines
        # from it to the pallets are tangent to the wheel, so rocking moves each pallet in and out along the radius.
        Ce = self.Ce - mv.pivot
        self.pal = []; self.pal_frames = []
        for s in (-1, 1):
            a = -math.pi / 2 + s * mv.span / 2
            rd = np.array([math.cos(a), math.sin(a)])
            inner = Ce + rd * (mv.esc_R - p0)
            ang = math.atan2(rd[1], rd[0])
            # outline in pallet coords: x along the radius (0 = inner end, outward +), y across (+ = anticlockwise side)
            # the bevel cuts the inner corner on the side the tooth leaves from: teeth move clockwise, so the
            # trailing (anticlockwise, +y) corner on the entry pallet ... both pallets bevel their +y corner
            w = width / 2
            poly = np.array([[bevel, -w], [length, -w], [length, w], [0.0, w], [0.0, -w + 0.0]])
            poly = np.array([[0.0, -w], [length, -w], [length, w], [bevel, w], [0.0, w - bevel * 0.9]])
            pts = _densify(poly, 0.01)
            c, s_ = math.cos(ang), math.sin(ang)
            Rm = np.array([[c, s_], [-s_, c]])
            self.pal.append(pts @ Rm + inner)
            self.pal_raw = getattr(self, "pal_raw", []); self.pal_raw.append(poly @ Rm + inner)
            self.pal_frames.append((poly, Rm, inner))
        self.arms = []

    def wheel_r(self, th):
        return MV.escape_r(self.mv.esc_N, self.mv.esc_R, th, 0.0)

    def pallets_at(self, anchor, raw=False, dy=0.0):
        """Pallet outlines in the plate frame, relative to the wheel centre (dy: the anchor lifted along +Y)."""
        c, s = math.cos(anchor), math.sin(anchor)
        R = np.array([[c, s], [-s, c]])
        off = self.mv.pivot - self.Ce + np.array([0.0, dy])
        return [p @ R + off for p in (self.pal_raw if raw else self.pal)]

    def depth(self, esc, anchor, dy=0.0):
        """Penetration (mm, >0 overlaps) of the pallets into the wheel at wheel angle esc (anticlockwise +)."""
        return max(self.depth_each(esc, anchor, dy))

    def depth_each(self, esc, anchor, dy=0.0):
        """Penetration of each pallet (entry, exit)."""
        out = []
        worst = -1.0
        for P, Pr in zip(self.pallets_at(anchor, dy=dy), self.pallets_at(anchor, raw=True, dy=dy)):
            r = np.hypot(P[:, 0], P[:, 1]); th = np.arctan2(P[:, 1], P[:, 0])
            d = self.wheel_r(th - esc) - r
            worst = max(worst, float(d.max()))
            # wheel tips inside the (convex) pallet
            lo = np.arctan2(P[:, 1], P[:, 0])
            tw = np.linspace(lo.min() - 0.05, lo.max() + 0.05, 1200) if np.ptp(lo) < math.pi else np.linspace(-math.pi, math.pi, 800)
            rw = self.wheel_r(tw - esc)
            W = np.c_[rw * np.cos(tw), rw * np.sin(tw)]
            inside = _inside_convex(Pr, W)
            if inside.any():
                worst = max(worst, float(inside.max()))
            out.append(worst)
            worst = -1.0
        return out

    def solve(self, times, anchor, free_rate, esc0, sub=8, tol=0.004, max_back=0.12, dy=None):
        """Wheel angle per time for a driven anchor angle (array) and a free-running rate (rad/s, >0, clockwise; an
        array allows the drive to change). Returns (esc, contact flag, recoil flag, worst residual depth)."""
        n = len(times)
        esc = np.zeros(n); contact = np.zeros(n, bool); worst = -1.0
        th = esc0
        rate = np.broadcast_to(np.asarray(free_rate, float), (n,))
        dy = np.zeros(n) if dy is None else np.asarray(dy, float)
        if self.depth(th, anchor[0], dy[0]) > tol:
            raise ValueError("start pose overlaps: %.3f mm" % self.depth(th, anchor[0], dy[0]))
        esc[0] = th
        for i in range(1, n):
            dt = (times[i] - times[i - 1]) / sub
            touched = False
            for k in range(1, sub + 1):
                u = k / sub
                a = anchor[i - 1] * (1 - u) + anchor[i] * u
                y = dy[i - 1] * (1 - u) + dy[i] * u
                D = lambda e: self.depth(e, a, y)
                # the anchor's move first: if a pallet now presses into a tooth, move the wheel the least way out
                if D(th) > tol:
                    cand = None
                    for de in np.arange(0.002, max_back, 0.002):
                        for sg in (1, -1):
                            if D(th + sg * de) <= tol:
                                cand = (sg, de); break
                        if cand:
                            break
                    if cand is None:
                        raise ValueError(f"cannot resolve at t={times[i]:.3f}")
                    sg, de = cand
                    lo, hi = th + sg * (de - 0.002), th + sg * de       # lo overlaps, hi clear
                    for _ in range(20):
                        mid = 0.5 * (lo + hi)
                        lo, hi = (mid, hi) if D(mid) > tol else (lo, mid)
                    th = hi; touched = True
                # then the drive: advance clockwise to the free angle or first contact
                tgt = th - rate[i] * dt
                if tgt < th and D(tgt) > tol:
                    lo, hi = tgt, th                          # hi is clear, lo overlaps
                    for _ in range(30):
                        mid = 0.5 * (lo + hi)
                        lo, hi = (mid, hi) if D(mid) > tol else (lo, mid)
                    tgt = hi; touched = True
                th = tgt
            esc[i] = th; contact[i] = touched
            worst = max(worst, self.depth(th, anchor[i], dy[i]))
        return esc, contact, worst


def _densify(poly, step):
    out = []
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        k = max(1, int(np.linalg.norm(b - a) / step))
        out.append(a + (b - a) * np.linspace(0, 1, k, endpoint=False)[:, None])
    return np.vstack(out)


def _rrect_pts(w, h, r, K):
    th = np.linspace(0, 2 * math.pi, K, endpoint=False)
    out = []
    for t in th:
        d = np.array([math.cos(t), math.sin(t)])
        lo, hi = 0.0, max(w, h)
        for _ in range(30):
            mid = 0.5 * (lo + hi); p = d * mid
            q = np.abs(p) - np.array([w / 2 - r, h / 2 - r])
            sd = np.linalg.norm(np.maximum(q, 0)) + min(max(q[0], q[1]), 0) - r
            lo, hi = (mid, hi) if sd < 0 else (lo, mid)
        out.append(d * lo)
    return np.array(out)


def _inside_convex(P, X):
    """Depth of points X inside convex polygon P (anticlockwise or clockwise); <=0 outside."""
    e = np.roll(P, -1, 0) - P
    n = np.c_[e[:, 1], -e[:, 0]]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    if np.sum(n * (P - P.mean(0))) < 0:
        n = -n                                            # outward normals
    d = (X[:, None, :] - P[None, :, :]) @ np.zeros(2) if False else np.einsum("kj,mkj->mk", n, X[:, None, :] - P[None, :, :])
    return -d.max(1)                                      # positive when every edge has the point inside


if __name__ == "__main__":
    import sys
    E = Escapement()
    mv = E.mv
    amp = float(sys.argv[1]) if len(sys.argv) > 1 else AMP
    t = np.arange(0, 3.0, 1 / 96)
    anc = amp * np.sin(2 * math.pi * t / 1.0)
    # find a clear start
    e0 = MV.LOCK_PHASE
    for k in range(200):
        if E.depth(e0, anc[0]) <= 0.004:
            break
        e0 -= 0.005
    esc, con, worst = E.solve(t, anc, 6 * math.pi, e0)
    step = 2 * math.pi / mv.esc_N
    print("worst residual depth %.4f mm; wheel turned %.3f teeth in 3 s" % (worst, (esc[0] - esc[-1]) / step))
    d = -np.diff(esc)
    for i in range(0, len(t), 4):
        print("%.3f anc %+.3f esc %+.4f  v %.3f %s" % (t[i], anc[i], esc[i], d[i - 1] / step * 96 if i else 0, "C" if con[i] else ""))
