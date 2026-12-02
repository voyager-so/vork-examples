"""Rigs for Clank and Peep: rigid parts, one world matrix per part per sample (96 Hz), no skinning.

Both are tin toys: every joint is a pivot, a slide or a spring, so rigid parts are the honest rig and nothing can
candy-wrap. Squash and stretch lives where the toys really have it: Clank's legs telescope, Peep stands on coil
springs. Feet are pinned while down. Each rig returns the world matrices it baked so audit.py can measure them.
"""
import math
import numpy as np
from mesh import merge, T, S, Rx, Ry, Rz, sphere, tube, torus, rounded_box
from common import align_y, disc, save_rgb
import textures as TX
import clank as CL
import peep as PP


def arr(x, n):
    x = np.asarray(x, float)
    return np.full(n, float(x)) if x.ndim == 0 else x


def mats(x, n):
    return [np.asarray(x, float)] * n if np.asarray(x).ndim == 2 else list(x)


# =============================================================================== Clank
C_FOOT = {sx: np.array([sx * 0.024, 0.0, 0.006]) for sx in (-1, 1)}
C_HIP = {sx: np.array([sx * 0.022, 0.036, 0.0]) for sx in (-1, 1)}
C_LEG = 0.02
C_SHOULDER = {sx: np.array([sx * 0.05, 0.1, 0.0]) for sx in (-1, 1)}
C_NECK = np.array([0.0, 0.138, 0.002])
L1, L2 = 0.032, 0.03
C_GRIP = 0.0085                      # wrist to the centre of the claw ring
C_ANT = np.array([0.04 + 0.008, 0.034, 0.0])
C_KEY = np.array([0.0, 0.084, -0.032])
C_LAMP = np.array([0.0, 0.062 + 0.0095, -0.004])
C_EYE = {sx: np.array([sx * 0.019, 0.036, 0.0305]) for sx in (-1, 1)}
C_EYE_R = 0.0126
C_IRIS_R = 0.0072
C_PIVX = 0.0358                      # outer end of each sole's flat bottom (waddle pivot)
C_KEY_S = (1.45, 1.45, 1.2)
C_KEY_LOBE = 0.0135 * 1.45           # lobe centre from the shaft, after the key's scale


def clank_eye_prints():
    """The study's printed eye split in two so the gaze can move: a white disc with the black rim, and an iris
    disc (amber spokes, pupil, catchlights) that slides over it under the glass."""
    n = 512
    u, v = TX.disc_coords(n); px = 2.5 / n
    r = np.sqrt(u * u + v * v)
    base = np.ones((n, n, 3)) * np.array([0.92, 0.9, 0.84])
    m = TX.aa(-(r - 0.86), px)[..., None]
    base = base * (1 - m) + np.array([0.05, 0.04, 0.04]) * m
    # iris image: the disc fills the image circle (radius 1 = iris radius 0.57 of the eye)
    k = 0.55
    ang = np.arctan2(v, u)
    iris = np.array([0.85, 0.45, 0.05]) * (0.75 + 0.25 * (np.cos(ang * 24) * 0.5 + 0.5))[..., None]
    iris = iris * (1 - 0.5 * np.clip((r * k - 0.3) / 0.25, 0, 1))[..., None]
    ink = lambda mask, c: iris.__setitem__(slice(None), iris * (1 - mask[..., None]) + np.asarray(c) * mask[..., None])
    ink(TX.aa(-(r - 0.955), px), (0.1, 0.05, 0.02))
    ink(TX.aa(r - 0.27 / k, px), (0.02, 0.015, 0.015))
    ink(TX.aa(np.sqrt((u + 0.17 / k) ** 2 + (v - 0.17 / k) ** 2) - 0.11 / k, px), (0.97, 0.96, 0.92))
    ink(TX.aa(np.sqrt((u - 0.18 / k) ** 2 + (v + 0.2 / k) ** 2) - 0.045 / k, px), (0.9, 0.88, 0.85))
    return np.clip(base, 0, 1), np.clip(iris, 0, 1)


def uv_disc(r, y=0.0):
    d = disc(r, 64, y=y)
    d.uv = np.c_[0.5 + d.p[:, 0] / (2 * r), 0.5 + d.p[:, 2] / (2 * r)].astype(np.float32)
    return d


def clank_arm_pieces():
    up = merge([tube([[0, 0, 0], [0, -L1, 0]], 0.0072, segs=40), sphere(0.0088, 48, 24).xf(T(0, -L1, 0))])
    fore = tube([[0, 0, 0], [0, -L2, 0]], 0.0068, segs=40)
    W = align_y([0, -L2, 0], [0, -1, 0], hint=(0, 0, 1))
    cuff = torus(0.0074, 0.0019, 48, 12).xf(W)
    jaws = []
    for s in (-1, 1):
        t = np.linspace(0.45, 2.45, 30); R0 = 0.0078           # a slightly more open C than the study, to take a key lobe
        c = np.c_[s * R0 * np.sin(t), C_GRIP - R0 * np.cos(t), np.zeros_like(t)]
        jaws.append(tube(c, 0.003, segs=20, radii=0.0033 - 0.0013 * (t - 0.45) / 2.3))
    claw = merge(jaws + [sphere(0.0072, 48, 24, scale=(1.15, 0.8, 0.9)).xf(T(0, 0.003, 0))]).xf(W @ Ry(math.pi / 2))
    return up, fore, cuff, claw


class Clank:
    def __init__(self, sc, tags=("clank",)):
        self.sc = sc
        kw = {"light_link_tags": list(tags)}
        base, iris = clank_eye_prints()
        sc.image("c_eyebase", save_rgb("clank_eyebase", base)); sc.image("c_iris", save_rgb("clank_iris", iris))
        sc.mat("c_eyebase", {"base_color": {"image": "c_eyebase"}, "specular_roughness": 0.35})
        sc.mat("c_iris", {"base_color": {"image": "c_iris"}, "specular_roughness": 0.3})
        bp = CL.body_parts(); bp.pop("feet"); bp.pop("legs")
        self.torso_parts = []
        for k, (m, mat, w) in bp.items():
            sc.mesh("c_" + k, m, mat, wear=w, **kw); self.torso_parts.append("c_" + k)
        for sx in (-1, 1):
            f = rounded_box((0.036, 0.02, 0.054), 0.008, seg=12).xf(T(0, 0.01, 0) @ Ry(sx * 0.12))
            sc.mesh(f"c_foot{sx}", f, "red", wear=(0.006, 0.004), **kw)
            lg = merge([tube([[0, -C_LEG, 0], [0, 0, 0]], 0.0075, segs=40), torus(0.0082, 0.0018, 40, 10).xf(T(0, -0.014, 0))])
            sc.mesh(f"c_leg{sx}", lg, "tin", wear=(0.004, 0.003), **kw)
        hp = CL.head_parts()
        ant = merge([hp.pop("antenna")[0], hp.pop("antball")[0]])
        hp.pop("eyediscs")
        self.head_parts = []
        for k, (m, mat, w) in hp.items():
            k2 = dict(kw)
            if k in ("lampdome", "bulb", "domes"):
                k2["visible_shadow"] = False
            sc.mesh("ch_" + k, m, mat, wear=w, **k2); self.head_parts.append("ch_" + k)
        for sx in (-1, 1):
            sc.mesh(f"ch_eyebase{sx}", uv_disc(C_EYE_R, 0.0), "c_eyebase", **kw)
            sc.mesh(f"ch_iris{sx}", uv_disc(C_IRIS_R, 0.0), "c_iris", **kw)
        sc.mesh("ch_antenna", ant.xf(T(*(-C_ANT))), "chrome", **kw)
        sc.mesh("c_key", CL.key_mesh(), "brass", **kw)
        up, fore, cuff, claw = clank_arm_pieces()
        for sx in (-1, 1):
            sc.mesh(f"c_up{sx}", up, "red", wear=(0.0035, 0.003), **kw)
            sc.mesh(f"c_fore{sx}", fore, "red", wear=(0.0035, 0.003), **kw)
            sc.mesh(f"c_cuff{sx}", cuff, "tin", **kw)
            sc.mesh(f"c_claw{sx}", claw, "cream", wear=(0.002, 0.003), **kw)
        sc.light("c_lamp", "point", radius=0.0, energy=0.05, color=[1.0, 0.42, 0.2], translation=[0, 0.2, 0])

    # ---- forward kinematics of an arm from joint angles: returns shoulder frame and forearm frame
    @staticmethod
    def arm_fk(torso, sx, a, f, e, side_elbow=False):
        U = torso @ T(*C_SHOULDER[sx]) @ Rz(sx * a) @ Rx(-f)
        F = U @ T(0, -L1, 0) @ (Rz(sx * e) if side_elbow else Rx(-e))
        return U, F

    def bake(self, A, P, lamp_w=0.05):
        """P: root (4x4 or list), roll, y, tpitch, hyaw, hpitch, hroll, gaze (2,) or (n,2) in mm-ish units [-1,1],
        key (angle), lamp (level), ant (pitch, roll arrays), arms {sx: dict(a,f,e[,side]) or dict(U=[..], F=[..])}."""
        n = len(A.times)
        root = mats(P["root"], n)
        roll = arr(P.get("roll", 0), n); y = arr(P.get("y", 0), n); tp = arr(P.get("tpitch", 0), n)
        air = arr(P.get("air", 0), n)                 # >0: height of the soles above the ground (a hop)
        yaw_b = arr(P.get("twist", 0), n)             # body twist about the vertical, feet stay
        fdz = {sx: arr(P.get("foot_dz", {}).get(sx, 0.0), n) for sx in (-1, 1)}
        torso, rock, feet, legs = [], [], {-1: [], 1: []}, {-1: [], 1: []}
        for i in range(n):
            pv = -C_PIVX if roll[i] >= 0 else C_PIVX
            R = T(pv, 0, 0.006) @ Rz(roll[i]) @ T(-pv, 0, -0.006)
            Pm = T(0, 0.036, 0) @ Rx(tp[i]) @ T(0, -0.036, 0)           # pitch at the hips
            rk = root[i] @ T(0, air[i], 0) @ R
            rock.append(rk)
            torso.append(rk @ T(0, y[i], 0) @ Ry(yaw_b[i]) @ Pm)
            for sx in (-1, 1):
                dz = fdz[sx][i]
                if air[i] > 0:
                    dangle = T(0, 0.006, -0.02) @ Rx(0.25 * min(1.0, air[i] / 0.012)) @ T(0, -0.006, 0.02)
                    Fm = rk @ T(*C_FOOT[sx]) @ dangle
                else:
                    Fm = rk @ T(0, 0, dz) @ T(*C_FOOT[sx])
                feet[sx].append(Fm)
                hipw = (torso[-1] @ np.r_[C_HIP[sx], 1.0])[:3]
                ank = (Fm @ np.array([-sx * 0.002, 0.016, -0.006, 1.0]))[:3]
                d = hipw - ank
                legs[sx].append(align_y(hipw, d, hint=torso[-1][:3, 2]) @ S(1, np.linalg.norm(d) / C_LEG, 1))
        for sx in (-1, 1):
            A.node(f"c_foot{sx}", feet[sx]); A.node(f"c_leg{sx}", legs[sx])
        for k in self.torso_parts:
            A.node(k, torso)
        hy = arr(P.get("hyaw", 0), n); hpt = arr(P.get("hpitch", 0), n); hr = arr(P.get("hroll", 0), n)
        head = [torso[i] @ T(*C_NECK) @ Ry(hy[i]) @ Rz(hr[i]) @ Rx(0.06 + hpt[i]) for i in range(n)]
        for k in self.head_parts:
            A.node(k, head)
        gz = np.asarray(P.get("gaze", (0.5, 0.33)), float)
        gz = np.tile(gz, (n, 1)) if gz.ndim == 1 else gz
        lim = C_EYE_R - C_IRIS_R - 0.0012
        for sx in (-1, 1):
            A.node(f"ch_eyebase{sx}", [head[i] @ T(*C_EYE[sx]) @ Rx(math.pi / 2) @ T(0, 0.0005, 0) for i in range(n)])
            A.node(f"ch_iris{sx}", [head[i] @ T(C_EYE[sx][0] + gz[i, 0] * lim, C_EYE[sx][1] + gz[i, 1] * lim, C_EYE[sx][2])
                                    @ Rx(math.pi / 2) @ T(0, 0.0008, 0) for i in range(n)])
        ap = arr(P.get("ant_p", 0), n); ar_ = arr(P.get("ant_r", 0), n)
        A.node("ch_antenna", [head[i] @ T(*C_ANT) @ Rx(ap[i]) @ Rz(ar_[i]) for i in range(n)])
        ka = arr(P.get("key", 0), n)
        keyM = [torso[i] @ T(*C_KEY) @ Rz(0.5 + ka[i]) @ S(*C_KEY_S) for i in range(n)]
        A.node("c_key", keyM)
        lamp = arr(P.get("lamp", 1.0), n)
        A.scalar(["materials", "bulb", "inputs", "emission_luminance"], 30.0 * np.minimum(lamp, 3.0))
        A.scalar(["nodes", "c_lamp", "energy"], lamp_w * lamp)
        A.node("c_lamp", [T(*(head[i] @ np.r_[C_LAMP, 1.0])[:3]) for i in range(n)], parts=("translation",))
        arms = {}
        for sx in (-1, 1):
            a = P["arms"][sx]
            if "U" in a:
                U, F = a["U"], a["F"]
            else:
                aa_, ff, ee = arr(a["a"], n), arr(a["f"], n), arr(a["e"], n)
                UF = [self.arm_fk(torso[i], sx, aa_[i], ff[i], ee[i], a.get("side", False)) for i in range(n)]
                U = [u for u, _ in UF]; F = [f for _, f in UF]
            A.node(f"c_up{sx}", U); A.node(f"c_fore{sx}", F); A.node(f"c_cuff{sx}", F); A.node(f"c_claw{sx}", F)
            arms[sx] = (U, F)
        self.out = dict(torso=torso, rock=rock, head=head, feet=feet, legs=legs, arms=arms, key=keyM)
        return self.out


def arm_to_grip(S_, C, n_plate, up=(0, 1, 0), hint_pole=None):
    """Shoulder at S_, claw ring centred on C with the jaws straddling a plate whose normal is n_plate. The forearm
    comes down onto C along -up. Returns (U, F, depth_error, tilt): depth_error is how far the ring centre is from
    C along the forearm (the bite depth absorbs it), tilt the forearm's angle from -up."""
    up = np.asarray(up, float); up = up / np.linalg.norm(up)
    E_des = np.asarray(C, float) + (L2 + C_GRIP) * up
    d = E_des - S_; E = S_ + L1 * d / np.linalg.norm(d)
    f = np.asarray(C, float) - E; dist = np.linalg.norm(f); f = f / dist
    W = E + L2 * f
    U = align_y(S_, S_ - E, hint=(0, 0, 1) if hint_pole is None else hint_pole)
    F = align_y(E, E - W, hint=n_plate)
    return U, F, dist - (L2 + C_GRIP), math.acos(np.clip(np.dot(-f, up), -1, 1))


def arm_to_point(S_, W, pole, hint=(0, 0, 1)):
    """Two-bone IK: shoulder S_, wrist target W, elbow toward `pole`. Returns (U, F, reach_error)."""
    d = np.asarray(W, float) - S_; dist = np.linalg.norm(d)
    dc = float(np.clip(dist, abs(L1 - L2) + 1e-4, L1 + L2 - 1e-4))
    dirv = d / max(dist, 1e-9)
    a = (L1 * L1 - L2 * L2 + dc * dc) / (2 * dc); h = math.sqrt(max(L1 * L1 - a * a, 0.0))
    p = np.asarray(pole, float) - S_; p = p - dirv * np.dot(p, dirv); p = p / max(np.linalg.norm(p), 1e-9)
    E = S_ + dirv * a + p * h
    Wc = S_ + dirv * dc
    U = align_y(S_, S_ - E, hint=hint)
    F = align_y(E, E - Wc, hint=hint)
    return U, F, dist - dc


# =============================================================================== Peep
class Peep:
    def __init__(self, sc, tags=("peep",)):
        self.sc = sc
        kw = {"light_link_tags": list(tags)}
        PP.materials(sc)
        n = 256
        u, v = TX.disc_coords(n); r = np.sqrt(u * u + v * v); px = 2.5 / n
        pup = np.ones((n, n, 3)) * np.array([0.2, 0.09, 0.03])
        ink = lambda mask, c: pup.__setitem__(slice(None), pup * (1 - mask[..., None]) + np.asarray(c) * mask[..., None])
        ink(TX.aa(r - 0.84, px), (0.015, 0.012, 0.012))
        ink(TX.aa(np.sqrt((u + 0.32) ** 2 + (v - 0.36) ** 2) - 0.27, px), (0.98, 0.97, 0.93))
        ink(TX.aa(np.sqrt((u - 0.36) ** 2 + (v + 0.38) ** 2) - 0.11, px), (0.9, 0.88, 0.85))
        base = np.ones((n, n, 3)) * np.array([0.93, 0.9, 0.82])
        m = TX.aa(-(r - 0.9), px)[..., None]; base = base * (1 - m) + np.array([0.05, 0.04, 0.04]) * m
        sc.image("p_eyebase", save_rgb("peep_eyebase", base)); sc.image("p_pupil", save_rgb("peep_pupil", pup))
        sc.mat("p_eye", {"base_color": {"image": "p_eyebase"}, "specular_roughness": 0.35})
        sc.mat("p_pupil", {"base_color": {"image": "p_pupil"}, "specular_roughness": 0.3})
        self.groups = {}
        for k, (m_, mat, w, g) in PP.parts().items():
            k2 = dict(kw)
            if k == "domes":
                k2["visible_shadow"] = False
            sc.mesh("p_" + k, m_, mat, wear=w, **k2)
            self.groups.setdefault(g, []).append("p_" + k)
        self.pupil_r = PP.EYE_R * 0.6
        for sx in (-1, 1):
            sc.mesh(f"p_pupil{sx}", uv_disc(self.pupil_r, 0.0), "p_pupil", **kw)

    def bake(self, A, P):
        """P: root, y (body height offset: <0 squashes the springs), air (soles above ground), pitch, roll, yaw (body
        about its own centre, feet stay), hyaw, hpitch, hroll, beak (open angle), wing (flap angle), key (angle),
        gaze (2,) in [-1,1]."""
        n = len(A.times)
        root = mats(P["root"], n)
        y = arr(P.get("y", 0), n); air = arr(P.get("air", 0), n)
        pit = arr(P.get("pitch", 0), n); rol = arr(P.get("roll", 0), n); yw = arr(P.get("yaw", 0), n)
        body, feet, legs = [], {-1: [], 1: []}, {-1: [], 1: []}
        for i in range(n):
            base = root[i] @ T(0, air[i], 0)
            # body pivots about the hip line so the springs stay seated
            hipc = np.array([0.0, PP.HIP[1][1], PP.HIP[1][2]])
            B = base @ T(0, y[i], 0) @ T(*hipc) @ Ry(yw[i]) @ Rx(pit[i]) @ Rz(rol[i]) @ T(*(-hipc))
            body.append(B)
            for sx in (-1, 1):
                Fm = base @ T(*PP.FOOT[sx])
                if air[i] > 0:   # toes droop a little in the air
                    Fm = Fm @ Rx(0.35 * min(1.0, air[i] / 0.008))
                feet[sx].append(Fm)
                # spring from the hip (on the body) down to the foot plate's top: aim and scale it
                hipw = (B @ np.r_[PP.HIP[sx], 1.0])[:3]
                footw = (Fm @ np.array([0, 0.0024, 0, 1.0]))[:3]
                d = hipw - footw; L = np.linalg.norm(d)
                M = align_y(hipw, d, hint=B[:3, 2]) @ S(1, L / PP.LEG, 1)
                legs[sx].append(M)
        for sx in (-1, 1):
            A.node(f"p_foot{sx}", feet[sx]); A.node(f"p_leg{sx}", legs[sx])
        for k in self.groups["body"]:
            A.node(k, body)
        hy = arr(P.get("hyaw", 0), n); hpt = arr(P.get("hpitch", 0), n); hr = arr(P.get("hroll", 0), n)
        head = [body[i] @ T(*PP.HEAD_C) @ Ry(hy[i]) @ Rx(hpt[i]) @ Rz(hr[i]) for i in range(n)]
        for k in self.groups["head"]:
            A.node(k, head)
        gz = np.asarray(P.get("gaze", (0.0, 0.0)), float)
        gz = np.tile(gz, (n, 1)) if gz.ndim == 1 else gz
        lim = PP.EYE_R - self.pupil_r - 0.0006
        for sx in (-1, 1):
            M, _ = PP.eye_frame(sx)
            A.node(f"p_eye{sx}", [head[i] @ M for i in range(n)])
            # the pupil slides in the eye plane: local x is screen-right-ish, local -z is up (see uv_disc)
            A.node(f"p_pupil{sx}", [head[i] @ M @ T(gz[i, 0] * lim, 0.0003, -gz[i, 1] * lim) for i in range(n)])
        lid = arr(P.get("lid", 0), n)                 # 0 open .. 1 closed
        for sx in (-1, 1):
            M, _ = PP.eye_frame(sx)
            A.node(f"p_lid{sx}", [head[i] @ M @ T(0, PP.LID_C, 0) @ Rx(-PP.LID_OPEN * (1 - lid[i])) for i in range(n)])
        bk = arr(P.get("beak", 0), n)
        Bk = align_y(PP.BEAK_AT, [0, 1, 0], hint=PP.BEAK_DIR)        # +Z along the beak
        ku, kl = (0.5, 0.5) if P.get("beak_sym") else (0.35, 0.65)
        A.node("p_beak_up", [head[i] @ Bk @ Rx(-ku * bk[i]) for i in range(n)])
        A.node("p_beak_lo", [head[i] @ Bk @ Rx(kl * bk[i]) for i in range(n)])
        wg = arr(P.get("wing", 0), n)
        for sx in (-1, 1):
            A.node(f"p_wing{sx}", [body[i] @ T(*PP.WING_HINGE[sx]) @ Rz(sx * wg[i]) for i in range(n)])
        ka = arr(P.get("key", 0), n)
        keyM = [body[i] @ T(*PP.KEY_BASE) @ Ry(ka[i]) for i in range(n)]
        A.node("p_key", keyM)
        self.out = dict(body=body, head=head, feet=feet, legs=legs, key=keyM, beak=[head[i] @ Bk for i in range(n)])
        return self.out
