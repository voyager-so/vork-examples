"""How does a wind-up toy keep time? The ten animated shots of the film, timed to the recorded narration.

    python3 shots.py [s01 s02 ...]       # generated/f_<shot>.json + .bin + .anchors.json; no names = all

Each shot is its own 3D scene (render.duration = its length, 24 fps, motion blur) rendered to frames; the 2D layer
(labels, cards, captions; overlay.py) is a second vork pass, a canvas that paints those frames under animated
vector art. Labels pin to 3D points through the per-frame screen positions written here (<shot>.anchors.json).

Timing: cuts sit in the narration's pauses (scene/vo/vo_windup.json and the pauses measured in the recording);
every action lands on its phrase. Times below are shot-local seconds; the comment gives the film time of the phrase.
"""
import json, math, os, sys
import numpy as np
from scipy.interpolate import PchipInterpolator
from mesh import merge, T, S, Rx, Ry, Rz, rounded_box, tube, sphere
from common import Scene, Anim, keyed, ease, spring, BUILD, save_rgb
import movement as MV
import escape as ES
import clank as CL
import rig as RG

FPS = 24
RATE = 96                                   # animation samples per second (4 per frame)
# (shot, first frame, end frame) in film frames; 2122 frames = 88.417 s
SHOTS = [("s01", 0, 204), ("s02", 204, 318), ("s03", 318, 458), ("s04", 458, 612), ("s05", 612, 887),
         ("s06", 887, 1253), ("s07", 1253, 1444), ("s08", 1444, 1714), ("s09", 1714, 1864), ("s10", 1864, 2122)]
SHOT = {s: (a, b) for s, a, b in SHOTS}
VW, VH = 1920, 1080
IN = 0.01                                   # inside set: metres per movement mm
STEP = 2 * math.pi / 15                     # one escape tooth


def nframes(shot):
    a, b = SHOT[shot]
    return b - a


def dur(shot):
    return nframes(shot) / FPS


def kv(t, keys, fn=ease):
    """keyed() over an array of times."""
    return np.array([keyed(x, keys, fn) for x in np.atleast_1d(t)])


def integ(rate, dt):
    return np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * dt)])


# ============================================================================ the movement, solved
_PB = MV.build_parts
ESC = ES.Escapement()


def pallet_mesh(mv, k):
    """Pallet k (0 entry, 1 exit): the solver's outline, densified (straight edges), extruded with a small chamfer."""
    zc = 0.5 * (mv.Z["escape"][0] + mv.Z["escape"][1])
    return MV.extrude(ES._densify(ESC.pal_raw[k], 0.05), None, zc - 0.47, zc + 0.47, c=0.06)


SP_TURNS = 8


def spring_paths(mv):
    """Wound (w=1) and run-down (w=0) centre lines with the same vertices at the same polar angles, so a single
    morph between them is the true intermediate spiral (radius linear in w), and coils never overlap: the radial
    pitch between neighbouring turns stays above the ribbon thickness plus a gap for every w."""
    Nb = mv.wheelN["barrel"]
    rw = MV.MOD * Nb / 2 - 1.25 * MV.MOD - 0.7
    r_in, r_out = 1.6 + 0.2, rw - 0.5 - 0.2
    u = np.linspace(0, 1, SP_TURNS * 120)
    th = -u * SP_TURNS * 2 * math.pi
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    f1 = 0.36 * u + 0.64 * sm((u - 0.72) / 0.28)
    f0 = 1 - (0.36 * (1 - u) + 0.64 * sm((1 - u - 0.72) / 0.28))
    out = []
    for f in (f1, f0):
        r = r_in + (r_out - r_in) * f
        out.append(np.c_[r * np.cos(th), r * np.sin(th)])
    return out


def spring_meshes(mv):
    z0 = 0.3
    (w1, w0) = spring_paths(mv)
    a1, e1 = MV.ribbon(w1, 0.3, z0 + 0.35, 2.75, split=True)
    a0, e0 = MV.ribbon(w0, 0.3, z0 + 0.35, 2.75, split=True)
    return (a1, a0), (e1, e0)


ARM_BOW = 1.6


def anchor_arms(mv, bow=None):
    """Anchor arms from the hub out to the back (outer) end of each pallet, bowed outward so the tubes stay clear of
    the escape wheel's tips over the whole swing (checked by arm_clearance)."""
    from mesh import catmull
    bow = ARM_BOW if bow is None else bow
    zc = 0.5 * (mv.Z["escape"][0] + mv.Z["escape"][1])
    Ce = mv.C["escape"] - mv.pivot
    arms = []
    for k, s in enumerate((-1, 1)):
        P = ESC.pal_raw[k]
        q = 0.5 * (P[1] + P[2])                       # middle of the pallet's outer end
        rd = (q - Ce) / np.linalg.norm(q - Ce)
        mid = 0.5 * q + rd * bow + np.array([0, -0.4])
        path = catmull(np.array([[0, 0], mid, q - rd * 0.3]), 10)
        P3 = np.c_[path, np.full(len(path), zc)]
        arms.append(tube(P3, 0.55, segs=16, radii=np.linspace(0.75, 0.5, len(P3))).xf(T(0, 0, zc) @ S(1, 1, 0.75) @ T(0, 0, -zc)))
    hub = MV.revolve([(0, -0.7), (1.3, -0.7), (1.4, -0.45), (1.4, 0.45), (1.3, 0.7), (0, 0.7)], segs=48).xf(T(0, 0, zc) @ Rx(math.pi / 2))
    return merge(arms + [hub])


def build_parts(mv, wind=1.0):
    P = _PB(mv, wind)
    P.pop("pallets", None)
    P["pallet0"] = (pallet_mesh(mv, 0), "pallet0", "anchor")
    P["pallet1"] = (pallet_mesh(mv, 1), "pallet1", "anchor")
    P["anchor"] = (anchor_arms(mv), "steel", "anchor")
    (a1, a0), (e1, e0) = spring_meshes(mv)
    if wind >= 0.5:
        P["spring"] = (a1, "bluesteel", "spring"); P["spring_edge"] = (e1, "spring", "spring")
    else:
        P["spring"] = (a0, "bluesteel", "spring"); P["spring_edge"] = (e0, "spring", "spring")
    return P


MV.build_parts = build_parts                 # the desk's OpenClank uses the same movement
import explainer as EX                       # noqa: E402  (after the patch)


def movement_materials(sc, glow=8.0):
    MV.materials(sc, spring_glow=glow)
    for nm in ("pallet0", "pallet1"):
        sc.mat(nm, {"base_color": [0.55, 0.02, 0.04], "specular_roughness": 0.05, "coat_weight": 1.0,
                      "coat_roughness": 0.02, "subsurface_weight": 0.4, "subsurface_color": [0.9, 0.08, 0.1],
                        "subsurface_radius": 0.3, "emission_color": [1.0, 0.6, 0.3], "emission_luminance": 0.0})


def arm_clearance(mv):
    """Smallest gap (mm) between the anchor's arm tubes and the escape wheel's tip circle over the swing."""
    zc = 0.5 * (mv.Z["escape"][0] + mv.Z["escape"][1])
    arms = anchor_arms(mv)
    p = arms.p[:, :2]
    worst = 1e9
    for a in np.linspace(-ES.AMP * 1.1, ES.AMP * 1.1, 9):
        c, s = math.cos(a), math.sin(a)
        q = p @ np.array([[c, s], [-s, c]]) + mv.pivot - mv.C["escape"]
        r = np.hypot(q[:, 0], q[:, 1])
        near = r < mv.esc_R + 0.5
        if near.any():
            th = np.arctan2(q[near, 1], q[near, 0])
            for e in np.linspace(0, STEP, 12):
                worst = min(worst, float((r[near] - MV.escape_r(15, mv.esc_R, th - e)).min()))
    return worst


class Mech:
    """The escapement's clock. Mechanism time tau runs at a keyed rate against shot time (slow motion where the
    narration takes a beat apart); the anchor swings A sin(2 pi (tau - phase) / P) (with an optional lift dy while it
    drops into place), and the wheel is solved against it on a fine tau grid. Cached by its inputs."""

    def __init__(self, name, tau_max, free_rate, dy=None, period=1.0, phase=0.0, amp=ES.AMP, anchor=None):
        g = np.arange(0.0, tau_max + 1e-9, 1 / 480)
        anc = amp * np.sin(2 * math.pi * (g - phase) / period) if anchor is None else anchor(g)
        dyg = np.zeros_like(g) if dy is None else dy(g)
        fr = np.broadcast_to(np.asarray(free_rate(g) if callable(free_rate) else free_rate, float), g.shape)
        key = f"{len(g)}_{float(np.sum(anc)):.6f}_{float(np.sum(dyg)):.6f}_{float(np.sum(fr)):.4f}"
        cache = os.path.join(BUILD, f"mech_{name}.npz")
        if os.path.exists(cache) and str(np.load(cache)["key"]) == key:
            d = np.load(cache); esc = d["esc"]; con = d["con"]
        else:
            e0 = 0.0
            while ESC.depth(e0, anc[0], dyg[0]) > 0.004:
                e0 -= 0.003
            esc, con, worst = ESC.solve(g, anc, fr, e0, sub=3, dy=dyg)
            print(f"  mech {name}: {len(g)} steps, worst residual {worst:.4f} mm, {(esc[0] - esc[-1]) / STEP:.2f} teeth")
            np.savez(cache, key=key, esc=esc, con=con)
        self.g, self.esc_g, self.anc_g, self.dy_g = g, esc, anc, dyg
        vel = -np.gradient(esc, g) / STEP                       # teeth per tau-second
        imp = ((con > 0) & (vel > 0.4) & (vel < 4.0))            # sliding on a pallet face: the impulse
        dk = np.array([ESC.depth_each(e, a, y) for e, a, y in zip(esc[::4], anc[::4], dyg[::4])])
        near = np.repeat(np.argmax(dk, 1), 4)[:len(g)]          # which pallet the wheel is resting on
        self.imp_k = [np.where(imp & (near == k), 1.0, 0.0) for k in (0, 1)]
        self.imp_g = imp.astype(float)
        self.drops = g[1:][(vel[1:] > 8) & (vel[:-1] <= 8)]      # tau where each drop (tick) starts
        self.landings = g[1:][(vel[1:] <= 8) & (vel[:-1] > 8)]

    def at(self, tau):
        self.tau = tau
        self.esc = np.interp(tau, self.g, self.esc_g)
        self.anchor = np.interp(tau, self.g, self.anc_g)
        self.dy = np.interp(tau, self.g, self.dy_g)
        self.impulse = np.interp(tau, self.g, self.imp_g)
        self.impk = [np.interp(tau, self.g, x) for x in self.imp_k]
        return self

    def glow(self, A, level):
        for k in (0, 1):
            A.scalar(["materials", f"pallet{k}", "inputs", "emission_luminance"],
                     level * spring(self.impk[k], A.dt, 6.0, 0.9).clip(0, 1))


def tau_from(t, keys):
    """Mechanism time from (shot time, tau) keys, monotone cubic."""
    k = np.array(keys, float)
    return PchipInterpolator(k[:, 0], k[:, 1], extrapolate=True)(t)


# ============================================================================ the inside set (10:1)
def inside(name, shot, haze=0.15, parts=None, glow=8.0, warm=1.0):
    sc = Scene("f_" + name)
    n = nframes(shot)
    sc.render.update(resolution=[1920, 1080], duration=f"{n}/{FPS}", motion_blur={"shutter": 0.5},
                     aovs=[{"name": "fullbudget", "type": "value"}])
    mv = MV.Movement()
    movement_materials(sc, glow)
    P = build_parts(mv, 1.0)
    (a1, a0), (e1, e0) = spring_meshes(mv)
    SC = S(IN)
    keep = {}
    for k, (m, mat, arb) in P.items():
        if parts is not None and k not in parts:
            continue
        sc.mesh("m_" + k, m.xf(SC), mat)
        keep[k] = arb
    # the spring and its glowing edge can run down: a morph to the run-down coil
    for nm, (w1, w0) in (("m_spring", (a1, a0)), ("m_spring_edge", (e1, e0))):
        if nm[2:] not in keep:
            continue
        g = sc.geo[nm]
        g["morphs"] = {"run": {"POSITION": sc.blob.add(nm + ".runP", (w0.p - w1.p) * IN, "vec3"),
                               "NORMAL": sc.blob.add(nm + ".runN", w0.n - w1.n, "vec3")}}
    sc.mat("liner", {"base_color": [0.05, 0.025, 0.02], "base_metalness": 0.5, "specular_roughness": 0.5})
    from mesh import rounded_box as rb
    W, H, D = 0.86, 0.86, 0.75
    cav = rb((W, H, D), 0.12, seg=12).xf(T(0.03, 0.0, 0.6 - D / 2))
    f = cav.idx.reshape(-1, 3)
    cav.idx = f[~np.all(cav.p[f][:, :, 2] > 0.6 - 1e-4, axis=1)].reshape(-1)
    sc.mesh("cavity", cav, "liner")
    outer = MV.rrect(W, H, 0.1, 256) + np.array([0.03, 0.0])
    hole = MV.rrect(0.50, 0.42, 0.04, 256) + np.array([0.03, -0.08])
    sc.mesh("backwall", MV.extrude(outer, hole, 0.59, 0.6, c=0.002), "liner")
    sd = np.array([0.35, -0.42, -1.0]); sd /= np.linalg.norm(sd)
    sc.light("window", "sun", energy=6.0, angle=0.02, color=[1.0, 0.84, 0.62], rotation=EX._look_rot(sd))
    sc.light("fill", "rectangle", size=0.6, size_y=0.6, energy=3.0 * warm, color=[1.0, 0.7, 0.45],
             translation=[-0.25, 0.25, 0.45], target=[0, 0, 0], visible_camera=False)
    sc.light("kick", "rectangle", size=0.3, size_y=0.3, energy=2.5, color=[0.6, 0.8, 1.0],
             translation=[0.35, -0.3, 0.2], target=[0, 0, 0.04], visible_camera=False)
    sc.light("env", "environment", color=[0.9, 0.85, 0.8], energy=0.02)
    if haze > 0:
        sc.haze((0.84, 0.84, 0.6), (0.03, 0.0, 0.3), scattering=haze, anisotropy=0.6, variation=0.3, freq=8.0)
    A = Anim(dur(shot), RATE)
    return sc, A, mv, keep


def pose_movement(A, mv, keep, esc, anchor, dy=None, barrel=None, wind=None, arbor=None, spring_rot=None):
    """Key every movement part. esc: escape-wheel angle per sample; the train follows at its ratios unless barrel
    (its own angle) is given, as when the barrel runs straight into one wheel."""
    n = len(A.times)
    dy = np.zeros(n) if dy is None else dy
    for k, arb in keep.items():
        if arb is None:
            continue
        mats = []
        for i in range(n):
            if arb == "anchor":
                M = T(mv.pivot[0] * IN, (mv.pivot[1] + dy[i]) * IN, 0) @ Rz(anchor[i])
            elif arb in ("barrel", "spring"):
                c = mv.C["barrel"]
                a = barrel[i] if barrel is not None else mv.angle("barrel", esc[i])
                if arb == "spring" and spring_rot is not None:
                    a = spring_rot[i]
                M = T(c[0] * IN, c[1] * IN, 0) @ Rz(a)
            elif arb == "barrel_arbor":
                c = mv.C["barrel"]
                M = T(c[0] * IN, c[1] * IN, 0) @ Rz(0.0 if arbor is None else arbor[i])
            else:
                c = mv.C[arb]
                if barrel is not None:
                    a = barrel[i] * mv.ratio[arb] / mv.ratio["barrel"]
                else:
                    a = mv.angle(arb, esc[i])
                M = T(c[0] * IN, c[1] * IN, 0) @ Rz(a)
            mats.append(M)
        A.node("m_" + k, mats, parts=("translation", "rotation"))
    if wind is not None:
        for nm in ("m_spring", "m_spring_edge"):
            if nm[2:] in keep:
                A.scalar(["nodes", nm, "morph_weights", "run"], np.clip(1 - wind, 0, 1))


# ============================================================================ camera and labels
class Cam:
    def __init__(self, pos, tgt, lens, fstop=8.0, focus=None):
        self.pos = np.asarray(pos, float); self.tgt = np.asarray(tgt, float)
        self.lens = np.broadcast_to(np.asarray(lens, float), (len(self.pos),)).copy()
        self.fstop = fstop
        self.focus = np.linalg.norm(self.tgt - self.pos, axis=1) if focus is None else np.asarray(focus, float)

    def apply(self, sc, A, clip_start=0.005):
        sc.camera(self.pos[0], self.tgt[0], lens=float(self.lens[0]), fstop=self.fstop, focus=float(self.focus[0]),
                  clip_start=clip_start)
        A.node("cam", [T(*p) for p in self.pos], parts=("translation",))
        A.node("camtarget", [T(*p) for p in self.tgt], parts=("translation",))
        A.scalar(["materials", "lens", "inputs", "focus_distance"], self.focus)
        if np.ptp(self.lens) > 1e-6:
            A.scalar(["materials", "lens", "inputs", "lens"], self.lens)

    def project(self, i, p):
        C = self.pos[i]; f = self.tgt[i] - C; f /= np.linalg.norm(f)
        r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, f)
        d = np.asarray(p, float) - C
        x, y, z = d @ r, d @ u, d @ f
        k = self.lens[i] / 36.0
        return [VW / 2 + x / z * k * VW, VH / 2 - y / z * k * VW]


def cam_keys(t, keys):
    """keys: [(time, pos, target, lens)] eased between; returns Cam arrays."""
    pos = kv(t, [(k[0], k[1]) for k in keys]); tgt = kv(t, [(k[0], k[2]) for k in keys])
    lens = kv(t, [(k[0], k[3]) for k in keys])
    return pos.reshape(len(t), 3), tgt.reshape(len(t), 3), lens.reshape(len(t))


def write_anchors(shot, cam, A, pts, extra=None):
    """Per-frame screen positions of named world points (pts: name -> (n,3) per sample or (3,))."""
    n = nframes(shot)
    out = {"shot": shot, "frames": n, "pts": {}, "extra": extra or {}, "cam": []}
    for f in range(n):
        i = min(f * (RATE // FPS), len(A.times) - 1)
        out["cam"].append([[round(float(v), 6) for v in cam.pos[i]], [round(float(v), 6) for v in cam.tgt[i]], round(float(cam.lens[i]), 4)])
    for name, P in pts.items():
        P = np.asarray(P, float)
        row = []
        for f in range(n):
            i = min(f * (RATE // FPS), len(A.times) - 1)
            row.append([round(v, 2) for v in cam.project(i, P if P.ndim == 1 else P[i])])
        out["pts"][name] = row
    with open(os.path.join(BUILD, f"f_{shot}.anchors.json"), "w") as fh:
        json.dump(out, fh)


def m3(x, y, z):
    return np.array([x, y, z]) * IN


def finish(sc, A):
    sc.animation.append(A.layer())
    sc.write()


# ============================================================================ desk shots
def desk(name, shot, glow=6.0, haze=0.02):
    sc = Scene("f_" + name)
    n = nframes(shot)
    sc.render.update(resolution=[1920, 1080], duration=f"{n}/{FPS}", motion_blur={"shutter": 0.5},
                     aovs=[{"name": "fullbudget", "type": "value"}])
    CL.materials(sc)
    movement_materials(sc, glow)
    ck = EX.OpenClank(sc, wind=1.0, glow=glow)
    CL.set_and_lights(sc)
    sc.mats["haze"]["inputs"]["scattering"] = [haze] * 3
    for nd in sc.nodes:
        if nd["name"] == "marble":
            nd["translation"] = [0.075, 0.0, -0.09]          # off the path he walks in s01 and s10
    A = Anim(dur(shot), RATE)
    return sc, A, ck


def walk(t, rate, amp, L=0.005, start=(0, 0, 0), yaw=0.0):
    """Waddle walk: rocking about the planted sole's outer edge; the lifted foot swings forward while the body
    glides; the planted foot stays put. Returns root matrices, roll, foot_dz per foot."""
    dt = t[1] - t[0]
    phi = integ(rate, dt) * 2 * math.pi
    c = phi / (2 * math.pi)
    p = 2 * L * c
    root = [T(*start) @ Ry(yaw) @ T(0, 0, pi_) for pi_ in p]
    roll = amp * np.sin(phi)
    fdz = {}
    for sx, sh in ((1, 0.0), (-1, 0.5)):
        cc = c - sh
        k = np.floor(cc); fr = cc - k
        pos = np.where(fr < 0.5, 2 * L * k + 2 * L * ease(fr / 0.5), 2 * L * (k + 1))
        fdz[sx] = pos - p - L / 2
    return root, roll, fdz, p


def clank_arms(n, **over):
    a = {-1: dict(a=np.full(n, 0.12), f=np.full(n, 0.15), e=np.full(n, 0.5)),
         1: dict(a=np.full(n, 0.12), f=np.full(n, 0.15), e=np.full(n, 0.5))}
    for k, v in over.items():
        a[k] = v
    return a


S01_START = np.array([-0.05, 0.0, -0.10])
S01_YAW = 0.35


def s01_motion(t):
    rate = kv(t, [(0, 2.0), (6.3, 2.0), (7.9, 0.0)], fn=lambda u: u)        # "until he runs down" 7.0-7.95
    rate = np.maximum(rate, 0) * kv(t, [(6.3, 1.0), (7.9, 0.0)], fn=lambda u: 1 - (1 - u) ** 0.5)
    amp = kv(t, [(0, 0.07), (6.6, 0.07), (7.95, 0.0)])
    return rate, amp


def shot_s01():
    sh = "s01"
    sc, A, ck = desk("s01", sh)
    t = A.times; n = len(t); dt = A.dt
    rate, amp = s01_motion(t)
    root, roll, fdz, p = walk(t, rate, amp, start=S01_START, yaw=S01_YAW)
    kspeed = kv(t, [(0, 1.3), (6.4, 1.3), (7.85, 0.0)])
    key = integ(kspeed, dt) * 2 * math.pi
    # head: a bob with the waddle, glances at us on "This is Clank" (1.1-1.8), droops as he runs down
    hyaw = kv(t, [(0, -0.15), (1.0, -0.15), (1.6, 0.25), (3.2, 0.25), (4.0, -0.1), (8.5, -0.1)])
    hpitch = kv(t, [(0, 0.0), (6.8, 0.0), (8.1, 0.3), (8.5, 0.3)])
    hp = spring(hpitch, dt, freq=3.0, damp=0.4) + 0.04 * np.sin(np.cumsum(rate) * dt * 4 * math.pi)
    hroll = spring(0.5 * roll, dt, freq=3.5, damp=0.3)
    lamp = kv(t, [(0, 1.0), (7.3, 1.0), (7.6, 0.4), (7.68, 0.8), (7.78, 0.15), (7.95, 0.0), (8.5, 0.0)])
    gaze = np.c_[kv(t, [(0, -0.1), (1.0, -0.1), (1.5, 0.25), (3.2, 0.25), (4.0, -0.05)]), kv(t, [(0, 0.2), (7.0, 0.2), (8.2, -0.2)])]
    arms = clank_arms(n)
    sw = np.sin(np.cumsum(rate) * dt * 2 * math.pi)
    for sx in (-1, 1):
        arms[sx]["f"] = 0.15 + 0.25 * sx * sw * (amp / 0.07)
        arms[sx]["e"] = 0.5 + 0.1 * (amp / 0.07)
    P = dict(root=root, roll=roll, foot_dz=fdz, key=key, hyaw=hyaw, hpitch=hp, hroll=hroll, lamp=lamp, gaze=gaze, arms=arms)
    out = ck.bake_open(A, P, door=0.0, esc=MV.LOCK_PHASE, anchor=0.0, inner_w=0.0)
    # camera: low and in front, easing back a little as he comes toward us; focus follows him
    torso_c = np.array([(M @ np.array([0, 0.09, 0, 1.0]))[:3] for M in out["torso"]])
    tgt = spring(torso_c + np.array([0.0, 0.015, 0.0]), dt, freq=0.6, damp=0.9)
    pos = kv(t, [(0, (0.07, 0.125, 0.50)), (8.5, (0.10, 0.118, 0.56))])
    head = np.array([(M @ np.array([0.022, 0.058, 0.004, 1.0]))[:3] for M in out["head"]])
    eyes = np.array([(M @ np.array([0, 0.036, 0.03, 1.0]))[:3] for M in out["head"]])
    cam = Cam(pos, tgt, 46, fstop=5.6, focus=spring(np.linalg.norm(eyes - pos, axis=1), dt, 1.5, 0.9))
    cam.apply(sc, A)
    write_anchors(sh, cam, A, {"head": head})
    finish(sc, A)
    return dict(root=root[-1], p=p[-1])


def end_root_s01():
    t = np.arange(int(round(dur("s01") * RATE)) + 1) / RATE
    rate, amp = s01_motion(t)
    root, roll, fdz, p = walk(t, rate, amp, start=S01_START, yaw=S01_YAW)
    return root[-1], {sx: fdz[sx][-1] for sx in fdz}


def local(R, p):
    return (R @ np.r_[p, 1.0])[:3]


def shot_s02():
    """Behind him: he lifts his head, looks back over his shoulder at us (9.07 "So why doesn't..."), flicks the
    catch, the door springs open (11.74 "Let's look inside"), and we push in to the brass."""
    sh = "s02"; t0 = 8.5
    sc, A, ck = desk("s02", sh)
    t = A.times; n = len(t); dt = A.dt
    R0, fdz0 = end_root_s01()
    hyaw = spring(kv(t, [(0, -0.1), (0.75, -0.1), (1.7, 1.95), (4.75, 1.95)]), dt, freq=2.2, damp=0.55)
    twist = kv(t, [(0, 0.0), (0.8, 0.0), (1.8, -0.3), (4.75, -0.3)])
    hpitch = spring(kv(t, [(0, 0.3), (0.55, 0.3), (1.2, -0.12), (4.75, -0.12)]), dt, freq=2.5, damp=0.5)
    hroll = kv(t, [(0, 0.0), (1.0, 0.0), (1.8, 0.16), (4.75, 0.16)])
    gaze = np.c_[kv(t, [(0, 0.0), (1.2, 0.0), (1.6, 0.9), (4.75, 0.9)]), kv(t, [(0, -0.2), (1.0, -0.2), (1.6, 0.1), (4.75, 0.1)])]
    lamp = kv(t, [(0, 0.0), (0.6, 0.0), (0.75, 0.6), (0.8, 0.2), (0.95, 1.0), (4.75, 1.0)])
    # left arm (camera side) flicks back to the catch at 11.0-11.5 and drops back
    arms = clank_arms(n)
    arms[1] = dict(a=kv(t, [(0, 0.12), (2.3, 0.12), (2.85, 0.55), (3.25, 0.55), (3.8, 0.2), (4.75, 0.2)]),
                   f=kv(t, [(0, 0.15), (2.3, 0.15), (2.85, -0.75), (3.1, -0.85), (3.25, -0.75), (3.8, -0.1), (4.75, -0.1)]),
                   e=kv(t, [(0, 0.5), (2.3, 0.5), (2.85, 0.6), (3.8, 0.4), (4.75, 0.4)]))
    door = spring(kv(t, [(0, 0.0), (3.05, 0.0), (3.2, 1.9), (4.75, 1.9)], fn=lambda u: u), dt, freq=2.0, damp=0.35)
    door = np.clip(door, 0, 2.3)
    inner = kv(t, [(0, 0.0), (3.1, 0.0), (3.9, 0.03), (4.75, 0.03)])
    P = dict(root=R0, foot_dz=fdz0, key=np.full(n, 0.0), twist=twist, hyaw=hyaw, hpitch=hpitch, hroll=hroll, lamp=lamp,
             gaze=gaze, arms=arms)
    out = ck.bake_open(A, P, door=door, esc=MV.LOCK_PHASE, anchor=0.0, inner_w=inner)
    pos = np.array([local(R0, p) for p in kv(t, [(0, (0.40, 0.14, -0.38)), (3.35, (0.38, 0.135, -0.36)), (4.75, (0.085, 0.062, -0.16))]).reshape(n, 3)])
    tgt = np.array([local(R0, p) for p in kv(t, [(0, (0.0, 0.112, -0.03)), (3.35, (0.0, 0.108, -0.03)), (4.75, (0.0, 0.07, -0.03))]).reshape(n, 3)])
    cam = Cam(pos, tgt, 38, fstop=4.0)
    cam.apply(sc, A)
    write_anchors(sh, cam, A, {})
    finish(sc, A)


def shot_s10():
    """Back on the desk (78.17 "So a clock doesn't keep time by moving."): the door swings shut, the camera comes
    round to his front, he waves on "Every tick you hear" (82.79), turns his head to go and ticks away; the lamp
    blinks on the last tick (86.0). Fade to black in the 2D pass."""
    sh = "s10"
    sc, A, ck = desk("s10", sh)
    t = A.times; n = len(t); dt = A.dt
    R0, _ = end_root_s01()
    # standing until 6.8, then walking forward (his +Z), winding back up from rest
    rate = kv(t, [(0, 0.0), (6.7, 0.0), (7.3, 2.0), (10.75, 2.0)])
    amp = kv(t, [(0, 0.0), (6.7, 0.0), (7.2, 0.07), (10.75, 0.07)])
    tt = t
    root_l, roll, fdz, p = walk(tt, rate, amp)
    root = [R0 @ M for M in root_l]
    kspeed = kv(t, [(0, 0.0), (0.4, 0.0), (1.2, 1.3), (10.75, 1.3)])
    key = integ(kspeed, dt) * 2 * math.pi
    door = spring(kv(t, [(0, 1.9), (0.25, 1.9), (0.75, 0.0), (10.75, 0.0)], fn=lambda u: u * u), dt, freq=3.0, damp=0.5)
    door = np.clip(door, 0.0, 2.0)
    # where the camera is (azimuth about him, his frame): from behind-left round to his front-left side
    az = kv(t, [(0, 2.25), (1.1, 2.25), (3.6, 0.55), (6.6, 0.75), (10.75, 1.15)])
    dist = kv(t, [(0, 0.44), (3.6, 0.45), (10.75, 0.52)])
    hgt = kv(t, [(0, 0.15), (3.6, 0.125), (10.75, 0.12)])
    cpl = np.c_[dist * np.sin(az), hgt, dist * np.cos(az)]
    # he looks at us once we are round (80.66 "It keeps time by stopping"), then ahead as he walks
    cam_yaw = np.arctan2(cpl[:, 0], cpl[:, 2])
    look = kv(t, [(0, 0.0), (1.5, 0.0), (3.0, 1.0), (6.4, 1.0), (7.4, 0.25), (10.75, 0.2)])
    hyaw = spring(np.clip(cam_yaw, -1.95, 1.95) * look, dt, freq=2.0, damp=0.6)
    hpitch = spring(kv(t, [(0, -0.05), (3.0, -0.12), (6.4, -0.12), (7.4, 0.0)]), dt, freq=2.5, damp=0.5)
    hroll = spring(kv(t, [(0, 0.0), (3.0, -0.1), (6.4, -0.12), (7.4, 0.0)]) + 0.5 * roll, dt, freq=3.5, damp=0.3)
    gaze = np.c_[0.9 * look * np.sign(cam_yaw), kv(t, [(0, 0.15), (10.75, 0.2)])]
    lamp = kv(t, [(0, 1.0), (8.25, 1.0), (8.3, 2.6), (8.45, 1.0), (10.75, 1.0)])
    arms = clank_arms(n)
    wave = kv(t, [(0, 0.0), (4.9, 0.0), (5.3, 1.0), (6.5, 1.0), (6.9, 0.0)])
    osc = np.sin((t - 5.2) * 2 * math.pi * 2.2)
    arms[1] = dict(a=0.12 + 1.13 * wave, f=0.15 + 0.0 * wave, e=0.5 + wave * (1.2 + 0.35 * osc), side=True)
    sw = np.sin(np.cumsum(rate) * dt * 2 * math.pi)
    arms[-1]["f"] = 0.15 + 0.25 * sw * (amp / 0.07)
    arms[1]["a"] = arms[1]["a"]
    P = dict(root=root, roll=roll, foot_dz=fdz, key=key, hyaw=hyaw, hpitch=hpitch, hroll=hroll, lamp=lamp, gaze=gaze,
             arms=arms)
    out = ck.bake_open(A, P, door=door, esc=MV.LOCK_PHASE, anchor=0.0, inner_w=kv(t, [(0, 0.03), (0.7, 0.0)]))
    torso_c = np.array([(M @ np.array([0, 0.095, 0, 1.0]))[:3] for M in out["torso"]])
    pos = np.array([local(R0, c) for c in cpl])
    tgt = spring(torso_c, dt, freq=0.7, damp=0.9)
    eyes = np.array([(M @ np.array([0, 0.036, 0.03, 1.0]))[:3] for M in out["head"]])
    cam = Cam(pos, tgt, 40, fstop=5.6, focus=spring(np.linalg.norm(eyes - pos, axis=1), dt, 1.5, 0.9))
    cam.apply(sc, A)
    write_anchors(sh, cam, A, {})
    finish(sc, A)


# ============================================================================ inside shots
B = MV.Movement().C["barrel"]; E = MV.Movement().C["escape"]; PV = MV.Movement().pivot
TRAIN = ["barrel", "barrel_arbor", "spring", "spring_edge", "wheel2", "wheel2_pinion", "wheel3", "wheel3_pinion",
         "wheel4", "wheel4_pinion", "escape", "escape_pinion", "plate", "chatons", "jewels", "screws"]
ANCHOR = ["anchor", "pallet0", "pallet1", "pend_rod", "pend_bob"]


def shot_s03():
    """Through the door and down to the barrel (13.25-15.6). "Every turn of the key coils a ribbon of steel tighter"
    (13.81-16.60): the arbor turns twice and the coil draws in; "the mainspring" (17.02) label; "Clank's battery"
    (18.01) caption."""
    sh = "s03"
    sc, A, mv, keep = inside("s03", sh)
    t = A.times; n = len(t); dt = A.dt
    wind = kv(t, [(0, 0.45), (0.6, 0.45), (3.4, 1.0), (5.84, 1.0)])
    arbor = -kv(t, [(0, 0.0), (0.6, 0.0), (3.4, 4 * math.pi), (5.84, 4 * math.pi)])
    glow = kv(t, [(0, 3.0), (0.6, 3.0), (3.4, 10.0), (4.6, 12.0), (5.84, 12.0)])
    A.scalar(["materials", "spring", "inputs", "emission_luminance"], glow)
    esc = np.full(n, MV.LOCK_PHASE); anc = np.zeros(n)
    pose_movement(A, mv, keep, esc, anc, wind=wind, arbor=arbor)
    pos, tgt, lens = cam_keys(t, [(0, m3(9, -7, 100), m3(0, 3, 0), 24), (0.25, m3(9, -7, 100), m3(0, 3, 0), 24),
                                  (3.0, m3(B[0] + 9, B[1] - 10, 30), m3(B[0], B[1], 1.5), 33),
                                  (5.84, m3(B[0] + 7.5, B[1] - 8.5, 26.5), m3(B[0] + 0.2, B[1], 1.5), 35)])
    cam = Cam(pos, tgt, lens, fstop=5.6)
    cam.apply(sc, A)
    write_anchors(sh, cam, A, {"spring": m3(B[0] + 3.2, B[1] + 1.5, 2.75), "barrel": m3(B[0], B[1], 2.0)})
    finish(sc, A)


def shot_s04():
    """The barrel straight into one wheel. "And it is impatient" (19.31): the coil trembles; "Hook it straight to a
    wheel" (20.89); "and it spins out in a few frantic turns" (22.66-25.0): three whipping turns, the coil slams out
    to the wall and the glow drains; dead stop at 5.25 (24.33)."""
    sh = "s04"
    sc, A, mv, keep = inside("s04", sh, parts=["barrel", "barrel_arbor", "spring", "spring_edge", "wheel2", "wheel2_pinion",
                                               "plate", "chatons", "jewels", "screws"])
    t = A.times; n = len(t); dt = A.dt
    T0, T1 = 3.55, 5.25
    u = np.clip((t - T0) / (T1 - T0), 0, 1)
    spin = 3.0 * 2 * math.pi * (1 - (1 - u) ** 2.2)          # fast start, slowing as the spring empties
    tremble = 0.006 * np.sin(t * 2 * math.pi * 11) * kv(t, [(0, 0), (0.3, 1), (1.2, 1), (1.6, 0.3), (T0, 0.6), (T0 + 0.01, 0)])
    barrel = -(spin + tremble)                                # clockwise seen from the front
    stop = kv(t, [(T1 - 0.02, 0.0), (T1 + 0.06, 1.0), (T1 + 0.4, 0.0)])
    barrel = barrel - 0.03 * stop                            # a little overshoot as it slams to a stop
    wind = 1 - (1 - (1 - u) ** 2.2)
    glow = kv(t, [(0, 12.0), (0.3, 14.0), (1.2, 14.0), (T0, 12.0), (T1, 1.0), (6.42, 0.8)])
    A.scalar(["materials", "spring", "inputs", "emission_luminance"], glow)
    pose_movement(A, mv, keep, np.zeros(n), np.zeros(n), barrel=barrel, wind=wind, spring_rot=barrel)
    W2 = mv.C["wheel2"]
    mid = 0.5 * (B + W2)
    pos, tgt, lens = cam_keys(t, [(0, m3(mid[0] + 12, mid[1] - 15, 40), m3(mid[0] + 1, mid[1], 2), 30),
                                  (6.42, m3(mid[0] + 10.5, mid[1] - 13, 36), m3(mid[0] + 0.5, mid[1], 2), 30)])
    cam = Cam(pos, tgt, lens, fstop=5.6)
    cam.apply(sc, A)
    write_anchors(sh, cam, A, {"barrel": m3(B[0], B[1], 3.0), "wheel2": m3(W2[0], W2[1], mv.Z["wheel2"][1])},
                  extra={"spin": [T0, T1]})
    finish(sc, A)


def shot_s05():
    """The train, no anchor yet. "So the spring drives a chain of gears" (26.08); "Each big wheel turns a smaller one
    faster" (28.21-30.25); "until a strong, slow pull" (30.55) / "becomes a quick, gentle spin" (33.07); "But fast is
    exactly what we don't want" (34.36-36.26): the escape wheel whirls up."""
    sh = "s05"
    sc, A, mv, keep = inside("s05", sh, parts=TRAIN)
    t = A.times; n = len(t); dt = A.dt
    rps = kv(t, [(0, 0.35), (8.5, 0.35), (10.0, 2.2), (11.46, 2.2)])
    esc = -integ(rps * 2 * math.pi, dt) + MV.LOCK_PHASE
    A.scalar(["materials", "spring", "inputs", "emission_luminance"], np.full(n, 10.0))
    pose_movement(A, mv, keep, esc, np.zeros(n), wind=np.full(n, 0.97))
    pos, tgt, lens = cam_keys(t, [(0, m3(15, -21, 58), m3(-1, 8, 3), 24), (11.46, m3(10, -15, 51), m3(-1, 7, 3), 24)])
    cam = Cam(pos, tgt, lens, fstop=8.0)
    cam.apply(sc, A)
    pts = {}
    for nm in mv.names:
        c = mv.C[nm]; pts[nm] = m3(c[0], c[1], mv.Z[nm][1] + (2.2 if nm == "barrel" else 0.6))
    write_anchors(sh, cam, A, pts, extra={"rps_escape": [[0, 0.35], [8.5, 0.35], [10.0, 2.2]],
                                          "ratio": {k: mv.ratio[k] for k in mv.names}})
    finish(sc, A)


def shot_s06():
    """The escapement. The wheel is still whirling; on "prisoner" (38.3-39.1) the anchor rises into place and the
    wheel is caught. Labels: "This is the escapement" (39.55), "a wheel with hooked teeth" (41.05), "an anchor rocking
    over it" (42.78). Then slow motion: "It catches a tooth" (44.73), "rocks" (46.47), "lets it slip" (47.66),
    "and catches the next" (48.99); back to speed for "Tick." (50.43) and "Tock." (51.26)."""
    sh = "s06"; t0 = 36.958
    sc, A, mv, keep = inside("s06", sh, parts=TRAIN + ANCHOR)
    t = A.times; n = len(t); dt = A.dt
    # tau: real time until the catch, then 0.6 (a beat every 0.83 s) under the labels, slow motion, back to 0.6.
    # The slow-motion keys are placed on drops measured from a first pass (see tick_keys).
    lift = lambda g: -1.6 * (1 - ease(np.clip((g - 1.30) / 0.28, 0, 1)))
    swing = lambda g: ES.AMP * np.sin(2 * math.pi * (g - 1.55)) * ease(np.clip((g - 1.15) / 0.55, 0, 1))
    rate = lambda g: np.where(g < 1.7, 2.2 * 2 * math.pi, 6 * math.pi)     # still whirling, then the drop speed
    mech = Mech("s06", 9.5, rate, dy=lift, anchor=swing)
    d = mech.drops[mech.drops > 1.8]
    j = int(np.argmin(np.abs(d - (1.7 + 0.6 * (8.3 - 1.7)))))
    keys = [(0.0, 0.0), (1.7, 1.7), (8.3, d[j]), (10.95, d[j + 1]), (12.4, d[j + 1] + 0.03), (13.49, d[j + 2]),
            (14.32, d[j + 3]), (15.3, d[j + 3] + 0.6 * 0.98)]
    tau = tau_from(t, keys)
    mech.at(tau)
    sp = 10.0
    A.scalar(["materials", "spring", "inputs", "emission_luminance"], np.full(n, sp))
    mech.glow(A, 1.2)
    pose_movement(A, mv, keep, mech.esc, mech.anchor, dy=mech.dy, wind=np.full(n, 0.96))
    pos, tgt, lens = cam_keys(t, [(0, m3(E[0] + 4.5, E[1] - 9.5, 50), m3(E[0] + 0.8, E[1] - 4.6, 6), 35),
                                  (15.25, m3(E[0] + 3.5, E[1] - 8.0, 44), m3(E[0] + 0.8, E[1] - 4.4, 6), 35)])
    cam = Cam(pos, tgt, lens, fstop=8.0)
    cam.apply(sc, A)
    zc = 0.5 * (mv.Z["escape"][0] + mv.Z["escape"][1])
    a = math.radians(150)
    wheel_pt = m3(E[0] + mv.esc_R * 0.92 * math.cos(a), E[1] + mv.esc_R * 0.92 * math.sin(a), mv.Z["escape"][1])
    # a point on the left arm's centre line (anchor frame), as anchor_arms builds it
    P0 = ESC.pal_raw[0]; q = 0.5 * (P0[1] + P0[2]); Ce = mv.C["escape"] - mv.pivot
    rd = (q - Ce) / np.linalg.norm(q - Ce); mid = 0.5 * q + rd * ARM_BOW + np.array([0, -0.4])
    arm_l = mid
    pv = lambda i, q: np.r_[(np.array([[math.cos(mech.anchor[i]), -math.sin(mech.anchor[i])],
                                        [math.sin(mech.anchor[i]), math.cos(mech.anchor[i])]]) @ q + PV + [0, mech.dy[i]]) * IN, zc * IN]
    palc = ESC.pal_raw[1].mean(0)                            # the right (exit) pallet, anchor frame
    write_anchors(sh, cam, A, {"wheel": wheel_pt,
                               "anchor": np.array([pv(i, arm_l) for i in range(n)]),
                               "pallet": np.array([pv(i, palc) + [0, 0, 0.5 * IN] for i in range(n)])},
                  extra={"drops": [float(x) for x in drop_times(t, tau, mech)]})
    finish(sc, A)


def drop_times(t, tau, mech):
    return np.interp(mech.drops, tau, t) if len(mech.drops) else []


def shot_s07():
    """Close on the exit pallet. "Each escaping tooth gives the anchor a tiny shove to keep it rocking" (52.74-56.12):
    slow motion through one impulse, the pallet glowing where the tooth pushes; "and how fast it rocks sets the pace
    of the whole machine" (56.72-59.58): pull back to the whole train, ticking at speed."""
    sh = "s07"
    sc, A, mv, keep = inside("s07", sh, parts=TRAIN + ANCHOR)
    t = A.times; n = len(t); dt = A.dt
    mech = Mech("s07", 4.0, 6 * math.pi, phase=0.25)
    d = mech.drops[mech.drops > 0.5][0]
    tau = tau_from(t, [(0, d - 0.2), (0.6, d - 0.13), (3.4, d - 0.005), (3.9, d + 0.03), (4.4, d + 0.2),
                       (7.96, d + 0.2 + 0.6 * 3.56)])
    mech.at(tau)
    A.scalar(["materials", "spring", "inputs", "emission_luminance"], np.full(n, 10.0))
    mech.glow(A, 1.0)
    pose_movement(A, mv, keep, mech.esc, mech.anchor, wind=np.full(n, 0.95))
    pos, tgt, lens = cam_keys(t, [(0, m3(E[0] + 7.5, E[1] - 9.0, 25), m3(E[0] + 4.0, E[1] - 4.4, 7.9), 50),
                                  (4.3, m3(E[0] + 7.0, E[1] - 8.6, 23.5), m3(E[0] + 4.0, E[1] - 4.5, 7.9), 50),
                                  (7.6, m3(6, -8, 62), m3(0, -2, 2), 26), (7.96, m3(6, -8, 62.5), m3(0, -2, 2), 26)])
    cam = Cam(pos, tgt, lens, fstop=8.0)
    cam.apply(sc, A)
    zc = 0.5 * (mv.Z["escape"][0] + mv.Z["escape"][1])
    palc = ESC.pal_raw[1][0] * 0.5 + ESC.pal_raw[1][4] * 0.5
    pv = lambda i, q: np.r_[(np.array([[math.cos(mech.anchor[i]), -math.sin(mech.anchor[i])],
                                        [math.sin(mech.anchor[i]), math.cos(mech.anchor[i])]]) @ q + PV) * IN, (zc + 0.5) * IN]
    write_anchors(sh, cam, A, {"pallet": np.array([pv(i, palc) for i in range(n)])},
                  extra={"drops": [float(x) for x in drop_times(t, tau, mech)], "impulse": mech.impulse[::4].round(3).tolist()})
    finish(sc, A)


def shot_s08():
    """The pendulum. "Make that rocking steady" (60.70), "and you can tell time" (62.31), "In 1656, Christiaan
    Huygens let a pendulum keep the beat" (63.86), "accurate to about fifteen seconds a day" (68.11)."""
    sh = "s08"
    sc, A, mv, keep = inside("s08", sh, parts=TRAIN + ANCHOR)
    t = A.times; n = len(t); dt = A.dt
    tau = 0.6 * t + 0.4
    mech = Mech("s08", 8.0, 6 * math.pi, phase=0.1).at(tau)
    A.scalar(["materials", "spring", "inputs", "emission_luminance"], np.full(n, 10.0))
    pose_movement(A, mv, keep, mech.esc, mech.anchor, wind=np.full(n, 0.94))
    pos, tgt, lens = cam_keys(t, [(0, m3(PV[0] - 13, PV[1] - 8, 52), m3(PV[0] + 3.5, PV[1] - 7.5, 5), 35),
                                  (11.25, m3(PV[0] - 10, PV[1] - 9.5, 47), m3(PV[0] + 3.5, PV[1] - 7.5, 5), 35)])
    cam = Cam(pos, tgt, lens, fstop=8.0)
    cam.apply(sc, A)
    zb = 0.5 * (mv.Z["escape"][0] + mv.Z["escape"][1]) - 1.4
    bob = lambda i: np.r_[(np.array([[math.cos(mech.anchor[i]), -math.sin(mech.anchor[i])],
                                      [math.sin(mech.anchor[i]), math.cos(mech.anchor[i])]]) @ [0, -mv.pend_len] + PV) * IN, zb * IN]
    write_anchors(sh, cam, A, {"pivot": m3(PV[0], PV[1], zb), "bob": np.array([bob(i) for i in range(n)])},
                  extra={"drops": [float(x) for x in drop_times(t, tau, mech)], "pend_len_px": None})
    finish(sc, A)


def shot_s09():
    """Pull back to the whole movement. "A good wristwatch does this eight times a second" (71.95), "almost seven
    hundred thousand stops a day" (75.0-77.1)."""
    sh = "s09"
    sc, A, mv, keep = inside("s09", sh, parts=TRAIN + ANCHOR)
    t = A.times; n = len(t); dt = A.dt
    tau = 0.6 * t + 0.4
    mech = Mech("s09", 4.6, 6 * math.pi, phase=0.3).at(tau)
    A.scalar(["materials", "spring", "inputs", "emission_luminance"], np.full(n, 10.0))
    pose_movement(A, mv, keep, mech.esc, mech.anchor, wind=np.full(n, 0.93))
    pos, tgt, lens = cam_keys(t, [(0, m3(3, -9, 40), m3(-1, -6, 0), 26), (6.25, m3(-6, 1, 53), m3(-1, 5, 0), 18)])
    cam = Cam(pos, tgt, lens, fstop=11.0)
    cam.apply(sc, A)
    write_anchors(sh, cam, A, {"escape": m3(E[0], E[1], 8.3)}, extra={"drops": [float(x) for x in drop_times(t, tau, mech)]})
    finish(sc, A)


ALL = {"s01": shot_s01, "s02": shot_s02, "s03": shot_s03, "s04": shot_s04, "s05": shot_s05, "s06": shot_s06,
       "s07": shot_s07, "s08": shot_s08, "s09": shot_s09, "s10": shot_s10}

if __name__ == "__main__":
    print("arm clearance to the escape wheel: %.3f mm" % arm_clearance(MV.Movement()))
    which = sys.argv[1:] or list(ALL)
    for w in which:
        print("==", w)
        ALL[w]()
