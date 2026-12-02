"""The acting engine for Toro: stands (feet planted on a stone or in a raft's frame), hops between them on
ballistic arcs, and keyed acting channels, sampled at 96 Hz into the pose arrays toro.bake() takes.

Contacts are exact by construction and then measured (audit.py): a planted foot is a fixed point of the stone or
of the raft's own frame; an airborne foot travels between two such points."""
import math
import numpy as np
import toro as TR
import setpiece as SP
from common import ss, Rx, Ry, Rz, FPS

G = 9.81
REST_D = TR.HIP_Y - TR.FOOT_R[1]
D_TO, D_LAND, D_TUCK = 0.0505, 0.0495, 0.0375       # hip above foot centre at take-off, touch-down and mid-air
BIG = dict(c=0.0085, q=0.14, lb=0.15, st=0.13, lf=0.20, B=0.0068, Q=0.27, lb2=0.10)
SMALL = dict(c=0.006, q=0.09, lb=0.05, st=0.07, lf=0.04, B=0.0045, Q=0.14, lb2=0.03)
OPENNESS = {"wide": 3, "open": 3, "half": 2, "low": 1, "shut": 0, "happy": 0, "tight": 0}


from mesh import sphere as _sphere
FOOT_P = _sphere(1.0, 48, 24, scale=tuple(TR.FOOT_R)).p.astype(float)
LOW = [i for i in range(len(FOOT_P)) if FOOT_P[i, 1] < -0.5 * TR.FOOT_R[1]]


def stone_top(x, z):
    return max(float(s.top(x, z)) for s in SP.STONES)


def keyed(t, keys):
    """Piecewise smoothstep through (time, value) keys."""
    if not keys: return 0.0
    if t <= keys[0][0]: return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            return v0 + (v1 - v0) * float(ss(t0, t1, t))
    return keys[-1][1]


def eye_keys(keys, blinks=()):
    """Add in-betweens to the eye shapes: lids pass through half and low on the way shut and back (one frame
    each), and each blink is half, low, shut (two frames), low, half."""
    f = 1.0 / FPS
    out = [keys[0]]
    for (t0, a), (t1, b) in zip(keys, keys[1:]):
        oa, ob = OPENNESS[a], OPENNESS[b]
        if b != "tight" and a != "tight" and abs(oa - ob) >= 2:
            mids = ["half", "low"] if oa > ob else ["low", "half"]
            if abs(oa - ob) == 2:
                mids = ["low"]
            for j, m in enumerate(mids):
                out.append((t1 - (len(mids) - j) * f, m))
        out.append((t1, b))
    for tb in blinks:
        cur = [n for (tk, n) in out if tk <= tb][-1]
        if OPENNESS[cur] < 3:
            continue
        out += [(tb, "half"), (tb + f, "low"), (tb + 2 * f, "shut"), (tb + 4 * f, "low"), (tb + 5 * f, "half"), (tb + 6 * f, cur)]
    return sorted(out, key=lambda k: k[0])


def switch(t, keys):
    """Replacement shapes change on frame boundaries (half a frame before the frame's centre)."""
    name = keys[0][1]
    for tk, nm in keys:
        if t >= (round(tk * FPS) - 0.5) / FPS:
            name = nm
    return name


class Act:
    def __init__(self, dur, stands, hops=(), raft=None, eyes=((0, "open"),), mouth=((0, "smile"),), blinks=(), **ch):
        """stands: dicts(kind 'stone'|'raft', g (x, z) world for a stone or raft-local for a raft, yaw world;
        for a raft the yaw is the world yaw at t_ref, the moment the feet come down).
        hops: dicts(c0, l, to, T, p=BIG|SMALL), hop j goes from stand j to stand j+1.
        ch: keyed channels twist, bow, side, sag (default 1), glow (default 1), dart, rise."""
        self.dur, self.stands, self.hops, self.raft = dur, list(stands), list(hops), raft
        self.eyes = eye_keys(list(eyes), blinks); self.mouth = list(mouth); self.ch = ch
        for j, s in enumerate(self.stands):
            if s["kind"] == "raft":
                s.setdefault("t_ref", self.hops[j - 1]["to"] + self.hops[j - 1]["T"] if j > 0 else 0.0)

    def raft_yaw(self, t):
        p, R = self.raft(t)
        return math.atan2(R[0, 2], R[2, 2])

    def c(self, name, t, default=0.0):
        k = self.ch.get(name)
        return keyed(t, k) if k else default

    def stand_frame(self, k, t):
        """World feet {side: (pos, R)}, base point, world yaw for stand k at time t."""
        s = self.stands[k]; g = s["g"]; feet = {}
        if s["kind"] == "stone":
            yaw = s["yaw"]
            for sd, sgn in (("L", -1), ("R", 1)):
                o = Ry(yaw) @ np.array([sgn * TR.FOOT_X, 0, TR.FOOT_Z]); x, z = g[0] + o[0], g[1] + o[2]
                Rf = Ry(yaw - sgn * 0.125); pos = np.array([x, stone_top(x, z) + TR.FOOT_R[1], z])
                W = FOOT_P @ Rf.T + pos                       # settle the sole onto the stone: its lowest point touches
                pos[1] -= min(W[i, 1] - stone_top(W[i, 0], W[i, 2]) for i in LOW)
                feet[sd] = (pos, Rf)
            base = 0.5 * (feet["L"][0][1] + feet["R"][0][1]) - TR.FOOT_R[1]
            return feet, np.array([g[0], base, g[1]]), yaw
        pos, R = self.raft(t)
        ly = s["yaw"] - self.raft_yaw(s["t_ref"])        # fixed on the deck from the moment of landing
        for sd, sgn in (("L", -1), ("R", 1)):
            o = Ry(ly) @ np.array([sgn * TR.FOOT_X, 0, TR.FOOT_Z])
            feet[sd] = (pos + R @ np.array([g[0] + o[0], TR.FOOT_R[1], g[1] + o[2]]), R @ Ry(ly - sgn * 0.125))
        return feet, pos + R @ np.array([g[0], 0, g[1]]), ly + self.raft_yaw(t)

    def hop_terms(self, t):
        dy = sy = fwd = 0.0
        for h in self.hops:
            p = h.get("p", SMALL); dy_to = D_TO - REST_D; dy_ld = D_LAND - REST_D; t_ld = h["to"] + h["T"]
            if h["c0"] <= t < h["l"]:
                k = float(ss(h["c0"], h["l"], t)); dy += -p["c"] * k; sy += -p["q"] * k; fwd += -p["lb"] * k
            elif h["l"] <= t < h["to"]:
                k = float(ss(h["l"], h["to"], t)); dy += -p["c"] * (1 - k) + dy_to * k; sy += -p["q"] + (p["q"] + p["st"]) * k
                fwd += -p["lb"] + (p["lb"] + p["lf"]) * k
            elif h["to"] <= t < t_ld:
                u = (t - h["to"]) / h["T"]
                sy += p["st"] * (1 - float(ss(0, 0.75, u))) - 0.02 * float(ss(0.75, 1, u))
                fwd += p["lf"] * (1 - float(ss(0.1, 0.9, u))) - p["lb2"] * float(ss(0.3, 1.0, u))
            elif t >= t_ld:
                tau = t - t_ld
                dy += math.exp(-9 * tau) * (dy_ld * math.cos(22 * tau) - p["B"] * math.sin(22 * tau))
                sy += -0.02 * math.exp(-30 * tau) - p["Q"] * math.exp(-10 * tau) * math.sin(24 * tau)
                fwd += -p["lb2"] * math.exp(-7 * tau) * math.cos(15 * tau)
        return dy, sy, fwd

    def poses(self, ts):
        N = len(ts)
        P = {k: np.zeros(N) for k in ("yaw", "fwd", "side", "sy", "glow", "dart", "fyawL", "fyawR")}
        P["org"] = np.zeros((N, 3)); P["footL"] = np.zeros((N, 3)); P["footR"] = np.zeros((N, 3))
        for k in ("eyes", "mouth", "plantL", "plantR", "Rext", "fRextL", "fRextR"):
            P[k] = []
        for i, t in enumerate(ts):
            t = float(t)
            dyh, syh, fwdh = self.hop_terms(t)
            k = 0; air = None
            for j, h in enumerate(self.hops):
                if t >= h["to"] + h["T"]: k = j + 1
                elif t >= h["to"]: k = j; air = (j, (t - h["to"]) / h["T"])
            rise = self.c("rise", t)
            side = self.c("side", t)
            if air is None:
                feet, base, wy = self.stand_frame(k, t)
                P["org"][i] = (base[0], base[1] + TR.HIP_Y + dyh + rise, base[2])
                P["yaw"][i] = wy + self.c("twist", t)
                for sd in "LR":
                    P["foot" + sd][i] = feet[sd][0]; P["fRext" + sd].append(feet[sd][1]); P["plant" + sd].append(self.stands[k]["kind"])
                if self.stands[k]["kind"] == "raft":      # the body takes half the raft's tilt; the legs take the rest
                    pos, R = self.raft(t); half = np.eye(3) + 0.5 * (R @ Ry(-self.raft_yaw(t)) - np.eye(3))
                    u_, _, vt = np.linalg.svd(half); P["Rext"].append(u_ @ vt)
                    tl = self.stands[k]["t_ref"]
                    if t > tl and tl > 0:                  # balance sway after coming down on a raft
                        tau = t - tl; side += self.stands[k].get("sway", 0.07) * math.exp(-1.8 * tau) * math.sin(2 * math.pi * 1.2 * tau)
                else:
                    P["Rext"].append(np.eye(3))
            else:
                j, u = air; h = self.hops[j]; t0 = h["to"]; t1 = h["to"] + h["T"]
                f0, b0, y0 = self.stand_frame(j, t0); f1, b1, y1 = self.stand_frame(j + 1, t1)
                dy0 = self.hop_terms(t0 - 1e-6)[0] + self.c("rise", t0); dy1 = D_LAND - REST_D + self.c("rise", t1)
                h0 = np.array([b0[0], b0[1] + TR.HIP_Y + dy0, b0[2]]); h1 = np.array([b1[0], b1[1] + TR.HIP_Y + dy1, b1[2]])
                hip = h0 + (h1 - h0) * u; hip[1] += 4 * (G * h["T"] ** 2 / 8) * u * (1 - u)
                P["org"][i] = hip
                ya = y0 + self.c("twist", t0); yb = y1 + self.c("twist", t1)
                dyaw = (yb - ya + math.pi) % (2 * math.pi) - math.pi
                P["yaw"][i] = ya + dyaw * float(ss(0.0, 1.0, u))
                for sd in "LR":
                    a, b = f0[sd][0], f1[sd][0]; lag = min(0.045, 0.014 / max(np.linalg.norm((b - a)[[0, 2]]), 1e-6)); e = u - lag * math.sin(2 * math.pi * u)   # feet trail, then reach (never more than 14 mm from the hip's own progress)
                    p = a + (b - a) * e
                    d0 = h0[1] - a[1]; d1 = h1[1] - b[1]
                    d = d0 + (D_TUCK - d0) * float(ss(0.0, 0.32, u)) if u < 0.5 else D_TUCK + (d1 - D_TUCK) * float(ss(0.68, 1.0, u))
                    p[1] = hip[1] - d
                    P["foot" + sd][i] = p
                    M = f0[sd][1] + (f1[sd][1] - f0[sd][1]) * e; u_, _, vt = np.linalg.svd(M)
                    P["fRext" + sd].append((u_ @ vt) @ Rx(0.45 * math.sin(math.pi * u))); P["plant" + sd].append(None)
                P["Rext"].append(np.eye(3))
            P["sy"][i] = self.c("sag", t, 1.0) + syh + 0.006 * math.sin(2 * math.pi * 0.45 * t)
            P["fwd"][i] = self.c("bow", t) + fwdh
            P["side"][i] = side
            P["glow"][i] = self.c("glow", t, 1.0)
            P["dart"][i] = self.c("dart", t)
            P["eyes"].append(switch(t, self.eyes)); P["mouth"].append(switch(t, self.mouth))
        return P
