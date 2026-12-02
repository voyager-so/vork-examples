"""How does a wind-up toy keep time? The first look development: storyboard boards and key stills, and the open-Clank
baking that shots.py reuses.

    python3 explainer.py [names...]       # generated/<name>.json + .bin; no names = everything

Two sets:
- desk: the character-study tabletop (sunny window key, wallpaper, toy blocks). Clank with an open-backed torso: a
  hinged tin door in his back, a dark liner inside, and the clockwork (movement.py) at 1:1 scale behind the door.
  His key moves up above the door, on the barrel's arbor.
- inside: the same movement at 10:1 (plate 54 x 74 cm) inside the dark tin cavity of his body, the open door behind
  the camera letting a warm shaft of window light in through thin haze.
2D labels (canvas.py) are composited over either set in vork.
"""
import math, sys
import numpy as np
from mesh import Mesh, merge, T, S, Rx, Ry, Rz, rounded_box, tube, box, sphere, revolve
from common import Scene, Anim, save_rgb, plain, align_y, room_env
import textures as TX
import clank as CL
import rig as RG
import movement as MV

BY0, BH, BW, BD = 0.034, 0.088, 0.088, 0.064
RT = 0.013                                    # torso corner radius
DOOR_W, DOOR_H, DOOR_C = 0.054, 0.046, (0.0, 0.0725)
HOLE_W, HOLE_H = 0.050, 0.042
HINGE_X = -DOOR_W / 2 - 0.0012               # hinge on Clank's right (-X); the door opens back and to his right
MV_SCALE = 0.001


def _movement_frame():
    mv = MV.Movement()
    cb = mv.C["barrel"]
    # Ry(pi) faces the movement out of his back (-Z); the barrel arbor lands on the key at (0, KEY_Y)
    key_y = 0.107
    plate_z = -0.0172
    M = T(cb[0] * MV_SCALE, key_y - cb[1] * MV_SCALE, plate_z) @ Ry(math.pi) @ S(MV_SCALE)
    return mv, M, key_y


MV_OBJ, MVM, KEY_Y = _movement_frame()
RG.C_KEY = np.array([0.0, KEY_Y, -BD / 2])
RG.C_KEY_S = (1.2, 1.2, 1.0)
KEY_LEVEL = -0.5                              # key angle that holds the wings level


# ------------------------------------------------------------------ Clank's open back
_BODY_PARTS = CL.body_parts
def _drop_back(m, zback, eps=2e-6):
    f = m.idx.reshape(-1, 3)
    keep = ~(np.all(m.p[f][:, :, 2] < zback + eps, axis=1))
    out = m.copy(); out.idx = f[keep].reshape(-1)
    return out


def door_print(w=640, h=544):
    """The door's lithograph: red field, cream pinstripe border, a cream gear emblem and four printed rivets."""
    y, x = np.mgrid[0:h, 0:w]
    u = (x + 0.5) / w; v = (y + 0.5) / h
    px = 1.5 / w
    col = np.ones((h, w, 3)) * np.array([0.5, 0.045, 0.03])
    ink = lambda mask, c: col.__setitem__(slice(None), col * (1 - mask[..., None]) + np.asarray(c) * mask[..., None])
    bd = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v) * h / w)
    ink(TX.aa(np.abs(bd - 0.07) - 0.008, px), (0.82, 0.72, 0.5))
    du = u - 0.5; dv = (v - 0.5) * h / w
    r = np.sqrt(du * du + dv * dv); a = np.arctan2(dv, du)
    teeth = 0.2 + 0.03 * np.clip(np.cos(a * 10) * 2.5, -1, 1)
    ink(TX.aa(r - teeth, px) * (1 - TX.aa(r - 0.1, px)), (0.82, 0.72, 0.5))
    ink(TX.aa(r - 0.045, px), (0.82, 0.72, 0.5))
    for cx in (0.12, 0.88):
        for cy in (0.14, 0.86):
            ink(TX.aa(np.sqrt((u - cx) ** 2 + ((v - cy) * h / w) ** 2) - 0.022, px), (0.85, 0.75, 0.55))
    return np.clip(col, 0, 1)


def open_body_parts():
    """CL.body_parts with the torso's back opened: a shell without its flat back face, a back plate with the
    door hole, and a dark liner (open at the back) so the inside reads as a tin box."""
    P = _BODY_PARTS()
    body = P["body"][0]
    P["body"] = (_drop_back(body, BY0 * 0 - BD / 2), "red", (0.007, 0.004))
    ow, oh = BW - 2 * RT, BH - 2 * RT
    outer = MV.rrect(ow + 0.0002, oh + 0.0002, 0.0004, 256) + np.array([0, BY0 + BH / 2])
    inner = MV.rrect(HOLE_W, HOLE_H, 0.004, 256) + np.array(DOOR_C)
    bp = MV.extrude(outer, inner, -BD / 2, -BD / 2 + 0.0009, c=0.0002)
    bp.uv = np.zeros((len(bp.p), 2), np.float32)
    P["backplate"] = (bp, "red", (0.0015, 0.0))
    lin = rounded_box((BW - 0.0018, BH - 0.0018, BD - 0.0018), RT - 0.0009, seg=16).xf(T(0, BY0 + BH / 2, 0))
    lin = _drop_back(lin, -BD / 2 + 0.0009)
    P["liner"] = (lin, "liner", None)
    # a rolled tin lip round the hole
    ring = np.c_[inner, np.full(len(inner), -BD / 2 - 0.0001)]
    ring = np.vstack([ring, ring[:1]])
    P["lip"] = (tube(ring, 0.0009, segs=12, caps=False), "tin", None)
    return P


def door_mesh():
    """Door in its hinge frame: hinge axis along +Y through the origin, panel along +X, outer face at z=0 facing -Z."""
    o = MV.rrect(DOOR_W, DOOR_H, 0.005, 256) + np.array([DOOR_W / 2 + 0.0012, 0.0])
    m = MV.extrude(o, None, 0.0, 0.0011, c=0.00035)
    m = m.xf(S(1, 1, -1))
    m.uv = np.c_[1 - (m.p[:, 0] - 0.0012) / DOOR_W, 0.5 - m.p[:, 1] / DOOR_H].astype(np.float32)
    m.uv = np.clip(m.uv, 0, 1)
    knob = sphere(0.0022, 24, 12, scale=(1, 1, 0.6)).xf(T(DOOR_W + 0.0005, 0, -0.0012))
    hinge = tube([[0, -DOOR_H / 2 + 0.003, -0.0006], [0, DOOR_H / 2 - 0.003, -0.0006]], 0.0013, segs=20)
    return m, merge([knob, hinge])


class OpenClank(RG.Clank):
    def __init__(self, sc, tags=("clank",), wind=1.0, glow=6.0):
        CL.body_parts, saved = open_body_parts, CL.body_parts
        try:
            super().__init__(sc, tags)
        finally:
            CL.body_parts = saved
        kw = {"light_link_tags": list(tags)}
        sc.mat("liner", {"base_color": [0.08, 0.05, 0.04], "base_metalness": 0.6, "specular_roughness": 0.45})
        sc.image("doorprint", save_rgb("doorprint", door_print()))
        sc.paint_mat("doorprint", "doorprint", paint_rough=0.3, coat=0.5, wear_amount=1.6, grime_amount=0.0)
        dm, dh = door_mesh()
        from common import wear_grime, fix_winding
        w_, g_ = wear_grime(fix_winding(dm), 0.0012, 0.0)
        sc.mesh("c_door", dm, "doorprint", wear=(w_ * 0.5, g_ * 0), **kw)
        sc.mesh("c_doorhw", dh, "tin", **kw)
        MV.materials(sc, spring_glow=glow)
        self.mv = MV_OBJ
        self.mvparts = MV.build_parts(self.mv, wind=wind)
        for k, (m, mat, arb) in self.mvparts.items():
            sc.mesh("m_" + k, m, mat, **kw)
        sc.light("c_inner", "point", radius=0.0, energy=0.02, color=[1.0, 0.75, 0.45], translation=[0, 0.07, -0.02])

    def bake_open(self, A, P, door=0.0, esc=0.0, anchor=0.0, inner_w=0.02):
        out = self.bake(A, P)
        n = len(A.times)
        door = RG.arr(door, n)
        torso = out["torso"]
        A.node("c_door", [torso[i] @ T(HINGE_X, DOOR_C[1], -BD / 2 - 0.0002) @ Ry(door[i]) for i in range(n)])
        A.node("c_doorhw", [torso[i] @ T(HINGE_X, DOOR_C[1], -BD / 2 - 0.0002) @ Ry(door[i]) for i in range(n)])
        esc = RG.arr(esc, n); anc = RG.arr(anchor, n)
        for k, (m, mat, arb) in self.mvparts.items():
            A.node("m_" + k, [torso[i] @ MVM @ MV.arbor_matrix(self.mv, arb, esc[i], anc[i]) for i in range(n)])
        A.node("c_inner", [T(*(torso[i] @ np.array([0, 0.072, -0.022, 1.0]))[:3]) for i in range(n)], parts=("translation",))
        A.scalar(["nodes", "c_inner", "energy"], np.full(n, inner_w))
        return out


# ------------------------------------------------------------------ the desk
def desk_scene(name, cpose, cam, door=0.0, res=(1920, 1080), dur=0.25, wind=1.0, glow=6.0, key_rps=0.0, esc_rate=0.0,
               inner_w=0.02, haze=0.02):
    sc = Scene(name)
    sc.render.update(resolution=list(res), duration=dur, motion_blur={"shutter": 0.5})
    CL.materials(sc)
    ck = OpenClank(sc, wind=wind, glow=glow)
    CL.set_and_lights(sc)
    sc.mats["haze"]["inputs"]["scattering"] = [haze] * 3
    A = Anim(dur); t = A.times
    cp = dict(arms={-1: dict(a=0.12, f=0.15, e=0.5), 1: dict(a=0.12, f=0.15, e=0.5)})
    cp.update(cpose)
    cp["key"] = key_rps * 2 * math.pi * t + cp.pop("key0", 0.0)
    esc = MV.LOCK_PHASE - esc_rate * t
    ck.bake_open(A, cp, door=door, esc=esc, anchor=cpose.get("anchor", 0.0), inner_w=inner_w)
    sc.camera(cam["pos"], cam["target"], lens=cam.get("lens", 50), fstop=cam.get("fstop", 4.0), focus=cam.get("focus"))
    sc.animation.append(A.layer())
    sc.write()
    return sc


# ------------------------------------------------------------------ inside (10:1)
IN_SCALE = 0.01


def inside_scene(name, cam, wind=1.0, glow=12.0, beat=0, frac=0.0, res=(1920, 1080), haze=0.15, shaft=1.0,
                 esc=None, anchor=None, extra=None, sun_dir=None, warm=1.0, dur=0.25):
    """The movement at 10:1 in the dark tin cavity of Clank's body. Movement plate frame: x right, y up, arbors
    toward the viewer (+Z); metres = mm * 0.01. The door opening is behind the camera at z = +0.6 m."""
    sc = Scene(name)
    sc.render.update(resolution=list(res), duration=dur)
    mv = MV.Movement()
    MV.materials(sc, spring_glow=glow)
    P = MV.build_parts(mv, wind=wind)
    e0, a0 = MV.locked_pose(mv, beat, frac)
    e0 = e0 if esc is None else esc
    a0 = a0 if anchor is None else anchor
    SC = S(IN_SCALE)
    for k, (m, mat, arb) in P.items():
        M = SC @ MV.arbor_matrix(mv, arb, e0, a0)
        sc.mesh("m_" + k, m.xf(M), mat)
    # the cavity: the inside of Clank's tin body around the plate (dark painted tin), open toward the door
    sc.mat("liner", {"base_color": [0.05, 0.025, 0.02], "base_metalness": 0.5, "specular_roughness": 0.5})
    W, H, D = 0.86, 0.86, 0.75
    cav = rounded_box((W, H, D), 0.12, seg=12).xf(T(0.03, 0.0, 0.6 - D / 2))
    f = cav.idx.reshape(-1, 3)
    cav.idx = f[~np.all(cav.p[f][:, :, 2] > 0.6 - 1e-4, axis=1)].reshape(-1)
    sc.mesh("cavity", cav, "liner")
    # door frame: the opening behind the camera, as a panel with a hole, lit from outside (window light)
    outer = MV.rrect(W, H, 0.1, 256) + np.array([0.03, 0.0])
    hole = MV.rrect(0.50, 0.42, 0.04, 256) + np.array([0.03, -0.08])
    fr = MV.extrude(outer, hole, 0.59, 0.6, c=0.002)
    sc.mesh("backwall", fr, "liner")
    # window light through the door: a sun from behind and above the camera, through the opening
    sd = np.asarray(sun_dir if sun_dir is not None else (0.35, -0.42, -1.0), float); sd /= np.linalg.norm(sd)
    rot = _look_rot(sd)
    sc.light("window", "sun", energy=6.0 * shaft, angle=0.02, color=[1.0, 0.84, 0.62], rotation=rot)
    # the spring's glow and a warm practical bounce inside, a cool kicker for rim on the teeth
    sc.light("fill", "rectangle", size=0.6, size_y=0.6, energy=3.0 * warm, color=[1.0, 0.7, 0.45],
             translation=[-0.25, 0.25, 0.45], target=[0, 0, 0], visible_camera=False)
    sc.light("kick", "rectangle", size=0.3, size_y=0.3, energy=2.5, color=[0.6, 0.8, 1.0],
             translation=[0.35, -0.3, 0.2], target=[0, 0, 0.04], visible_camera=False)
    sc.light("env", "environment", color=[0.9, 0.85, 0.8], energy=0.02)
    if haze > 0:
        sc.haze((0.84, 0.84, 0.6), (0.03, 0.0, 0.3), scattering=haze, anisotropy=0.6, variation=0.3, freq=8.0)
    if extra:
        extra(sc, mv, P)
    sc.camera(cam["pos"], cam["target"], lens=cam.get("lens", 35), fstop=cam.get("fstop", 5.6), focus=cam.get("focus"),
              clip_start=0.005)
    sc.write()
    sc.mv = mv
    return sc


def _look_rot(d):
    """Quaternion that turns -Z onto direction d (for a sun light shining along d)."""
    from common import quat_from_matrix
    z = -np.asarray(d, float); z /= np.linalg.norm(z)
    up = np.array([0, 1.0, 0]) if abs(z[1]) < 0.95 else np.array([1.0, 0, 0])
    x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x)
    m = np.eye(3); m[:, 0] = x; m[:, 1] = y; m[:, 2] = z
    return quat_from_matrix(m)


def mvp(name, mm, z=None):
    """A movement point (mm, plate frame) in the inside set's world (metres)."""
    p = np.array([mm[0], mm[1], 0.0 if z is None else z]) * IN_SCALE
    return p


# ------------------------------------------------------------------ boards and stills
def boards(res=(960, 540)):
    mv = MV_OBJ
    out = []
    # Clank's local frame: root turned so his back faces the camera side (+Z) for the open-door shots
    back_root = Ry(math.pi + 0.5)
    front_root = Ry(0.35)

    def wc(root, p):
        return (root @ np.r_[p, 1.0])[:3]

    # B1 walking toward us, door shut, key turning
    out.append(desk_scene("b01_walk", dict(root=front_root @ T(0, 0, 0.02), roll=0.07, hyaw=-0.25, hpitch=0.05, gaze=(-0.2, 0.2),
                                           arms={-1: dict(a=0.12, f=0.35, e=0.5), 1: dict(a=0.12, f=-0.25, e=0.45)}),
                          dict(pos=(0.09, 0.115, 0.56), target=(0.0, 0.11, 0.0), lens=42, fstop=4.0), door=0.0,
                          key_rps=1.2, res=res))
    # B2 looking back over his left shoulder, the door swung open on the brass
    cam_b = dict(pos=wc(back_root, (0.35, 0.16, -0.3)), target=wc(back_root, (0.0, 0.1, -0.03)), lens=42, fstop=4.0)
    out.append(desk_scene("b02_open", dict(root=back_root, twist=-0.3, hyaw=1.95, hpitch=-0.1, hroll=0.16, gaze=(0.9, 0.1), key0=KEY_LEVEL,
                                           arms={-1: dict(a=0.12, f=0.1, e=0.4), 1: dict(a=0.55, f=-0.75, e=0.6)}),
                          cam_b, door=1.9, res=res, inner_w=0.03))
    # B11 door shut, a wave goodbye; ticking on
    out.append(desk_scene("b11_bye", dict(root=Ry(-0.3), hyaw=0.2, hpitch=-0.12, hroll=-0.12, gaze=(0.2, 0.25), roll=-0.05,
                                          arms={-1: dict(a=1.25, f=0.15, e=1.7, side=True), 1: dict(a=0.1, f=0.1, e=0.4)}),
                          dict(pos=(0.1, 0.125, 0.55), target=(-0.01, 0.112, 0.0), lens=40, fstop=4.0), door=0.0, key_rps=1.2, res=res))
    return out


# inside-set reference points (movement mm)
def inside_boards(res=(960, 540), only=None):
    mv = MV.Movement()
    E = mv.C["escape"]; B = mv.C["barrel"]; Pv = mv.pivot
    m = lambda x, y, z: [x * IN_SCALE, y * IN_SCALE, z * IN_SCALE]
    jobs = {
        "b03_inside": dict(cam=dict(pos=m(10, -2, 78), target=m(0, 2, 4), lens=22, fstop=8.0)),
        "b04_spring": dict(cam=dict(pos=m(B[0] + 9, B[1] - 10, 26), target=m(B[0], B[1], 1.5), lens=35, fstop=5.6)),
        "b05_runaway": dict(cam=dict(pos=m(B[0] + 9, B[1] - 10, 26), target=m(B[0], B[1], 1.5), lens=35, fstop=5.6), wind=0.0, glow=1.0),
        "b06_train": dict(cam=dict(pos=m(22, -24, 40), target=m(0, 4, 3), lens=30, fstop=8.0)),
        "b07_escapement": dict(cam=dict(pos=m(E[0] + 5, E[1] - 9, 44), target=m(E[0] + 1.5, E[1] - 6.5, 6), lens=35, fstop=8.0)),
        "b08_pallet": dict(cam=dict(pos=m(E[0] + 10, E[1] - 11, 26), target=m(E[0] + 3.6, E[1] - 4.4, 7.6), lens=45, fstop=8.0), beat=0, frac=0.45),
        "b09_pendulum": dict(cam=dict(pos=m(Pv[0] - 12, Pv[1] - 9, 50), target=m(Pv[0] + 3.5, Pv[1] - 7.5, 5), lens=35, fstop=8.0), beat=1, frac=0.1),
        "b10_wide": dict(cam=dict(pos=m(0, 0, 58), target=m(0, 0, 0), lens=22, fstop=11.0)),
    }
    out = []
    for nm, kw in jobs.items():
        if only and nm not in only:
            continue
        out.append(inside_scene(nm, res=res, **kw))
    return out


def stills(only=None):
    """Round-1 key frames at 1920x1080: st_open (Clank shows his clockwork), st_train, st_spring (+ _2d), st_escapement (+ _2d)."""
    back_root = Ry(math.pi + 0.5)
    wc = lambda p: (back_root @ np.r_[p, 1.0])[:3]
    res = (1920, 1080)
    jobs = {
        "st_open": lambda: desk_scene("st_open", dict(root=back_root, twist=-0.3, hyaw=1.95, hpitch=-0.14, hroll=0.16, gaze=(0.9, 0.2),
                                                       key0=KEY_LEVEL, arms={-1: dict(a=0.12, f=0.1, e=0.4), 1: dict(a=0.55, f=-0.75, e=0.6)}),
                                      dict(pos=wc((0.36, 0.092, -0.36)), target=wc((0.0, 0.112, -0.03)), lens=40, fstop=4.5), door=1.9, res=res,
                                      inner_w=0.025),
        "st_train": lambda: inside_scene("st_train", res=res, haze=0.15, cam=dict(pos=[0.22, -0.24, 0.40], target=[0, 0.04, 0.03], lens=30, fstop=8.0)),
    }
    out = []
    for nm, fn in jobs.items():
        if only and nm not in only:
            continue
        out.append(fn())
    return out


def overlays(only=None):
    """2D explainer layers over the inside boards: generated/<board>_2d.json."""
    import canvas as CV
    mv = MV.Movement()
    E = mv.C["escape"]; B = mv.C["barrel"]; Pv = mv.pivot
    m = lambda x, y, z: [x * IN_SCALE, y * IN_SCALE, z * IN_SCALE]
    zc = 0.5 * (mv.Z["escape"][0] + mv.Z["escape"][1])
    jobs = {}

    def b07():
        s = CV.load("b07_escapement")
        a = math.radians(160)
        wheel = CV.project(s, m(E[0] + mv.esc_R * 0.9 * math.cos(a), E[1] + mv.esc_R * 0.9 * math.sin(a), 8.3))
        arm = CV.project(s, m(Pv[0] - 3.4, Pv[1] + 2.2, zc))
        pal = CV.project(s, m(E[0] + (mv.esc_R + 0.5) * math.cos(math.radians(-48)), E[1] + (mv.esc_R + 0.5) * math.sin(math.radians(-48)), zc + 0.5))
        return [CV.label("l-wheel", wheel, (wheel[0] - 110, wheel[1] - 40), "ESCAPE WHEEL", "hooked teeth, pushed by the spring", align="right"),
                CV.label("l-anchor", arm, (arm[0] - 260, arm[1] + 110), "ANCHOR", "rocks back and forth", align="right"),
                CV.label("l-pallet", pal, (pal[0] + 230, pal[1] + 100), "PALLET", "catches one tooth", color=CV.RED)]
    jobs["b07_escapement"] = b07

    def b04():
        s = CV.load("b04_spring")
        sp = CV.project(s, m(B[0] + 3.2, B[1] + 1.5, 2.75))
        return [CV.label("l-spring", sp, (400, 170), "MAINSPRING", "a ribbon of steel, wound tight", color=CV.CYAN, align="right"),
                CV.caption("c-battery", "Clank's battery")]
    jobs["b04_spring"] = b04

    def b05():
        s = CV.load("b05_runaway")
        c = CV.project(s, m(B[0], B[1], 2.0))
        return [CV.arc_arrow("spin1", c[0], c[1], 300, -150, 60, color=CV.RED, width=8, head=30),
                CV.arc_arrow("spin2", c[0], c[1], 360, 40, 230, color=CV.RED, width=6, head=26),
                CV.caption("c-run", "Unchecked: a few frantic turns, then nothing")]
    jobs["b05_runaway"] = b05

    def b06():
        s = CV.load("b06_train")
        out = []
        names = ["barrel", "wheel2", "wheel3", "wheel4", "escape"]
        speeds = ["slow, strong", "", "", "", "fast, gentle"]
        for k, nm in enumerate(names):
            c = mv.C[nm]; z = mv.Z[nm][1]
            p = CV.project(s, m(c[0], c[1], z + 0.6))
            r = 70 + 40 * (4 - k) * 0.5
            out.append(CV.arc_arrow(f"a{k}", p[0], p[1], r, -60 + 180 * (k % 2), 40 + 180 * (k % 2) if k % 2 else 40,
                                    color=CV.GOLD if k == 0 else (CV.CYAN if k == 4 else CV.INK), width=5 + (4 - k), head=20))
        pb = CV.project(s, m(B[0] - 9, B[1] + 6, 3)); pe = CV.project(s, m(E[0] + 6, E[1] - 3, 8))
        out.append(CV.label("l-slow", pb, (pb[0] - 120, pb[1] - 120), "SLOW, STRONG", color=CV.GOLD, align="right"))
        out.append(CV.label("l-fast", pe, (pe[0] - 260, pe[1] + 40), "FAST, GENTLE", color=CV.CYAN, align="right"))
        return out
    jobs["b06_train"] = b06

    def b08():
        s = CV.load("b08_pallet")
        a = math.radians(-48)
        tip = CV.project(s, m(E[0] + (mv.esc_R + 0.2) * math.cos(a), E[1] + (mv.esc_R + 0.2) * math.sin(a), zc + 0.5))
        return [CV.label("l-tick", tip, (tip[0] + 180, tip[1] - 260), "TICK", "a tooth slips, the next is caught", color=CV.GOLD),
                CV.caption("c-push", "each tooth gives the anchor a tiny shove", y=950)]
    jobs["b08_pallet"] = b08

    def b09():
        s = CV.load("b09_pendulum")
        bob = CV.project(s, m(Pv[0], Pv[1] - mv.pend_len, 6.4)); piv = CV.project(s, m(Pv[0], Pv[1], 6.4))
        L = math.hypot(bob[0] - piv[0], bob[1] - piv[1])
        out = [CV.arc_arrow("swing-r", piv[0], piv[1], L, 78, 62, color=CV.GOLD, width=6, head=24),
               CV.arc_arrow("swing-l", piv[0], piv[1], L, 102, 118, color=CV.GOLD, width=6, head=24)]
        return out + [CV.card("c-1656", 1120, 150, 680, 330, "1656", "Huygens hangs a pendulum on the\nescapement: about 15 seconds a day")]
    jobs["b09_pendulum"] = b09

    def b10():
        return [CV.card("c-watch", 1160, 640, 640, 330, "8 a second", "691,200 stops a day\nin a 28,800 bph watch", accent=CV.CYAN),
                CV.caption("c-stop", "A clock keeps time by stopping", y=80, size=54, color=CV.GOLD)]
    jobs["b10_wide"] = b10

    for nm, fn in jobs.items():
        if only and nm not in only:
            continue
        CV.wrap(nm, nm + "_2d", fn())


if __name__ == "__main__":
    which = sys.argv[1:]
    if not which or "desk" in which:
        boards()
    if not which or "inside" in which or any(w.startswith("b0") or w.startswith("b1") for w in which):
        inside_boards(only=[w for w in which if w.startswith("b")] or None)
    if "stills" in which or any(w.startswith("st_") for w in which):
        stills(only=[w for w in which if w.startswith("st_")] or None)
    if not which or "2d" in which or "inside" in which or any(w.startswith("b0") or w.startswith("b1") for w in which):
        overlays(only=[w for w in which if w.startswith("b")] or None)
