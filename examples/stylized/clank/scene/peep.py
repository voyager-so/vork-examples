"""Peep: a 7 cm lithographed-tin wind-up chick, Clank's small friend.

Shape language: round where Clank is square. An egg body on two coil-spring legs, a ball head with goggle eyes
(printed discs under glass, like Clank's), a two-part beak that opens, hinged tin wings, a three-bead crest, and
a butterfly key standing on its back (wing in the plane of the shaft, so its spin reads from any side).
Local frame: feet on y=0, facing +Z. Metres.
"""
import math
import numpy as np
from mesh import Mesh, merge, T, S, Rx, Ry, Rz, rounded_box, sphere, tube, torus, revolve, superellipsoid
from common import save_rgb, plain, hemisphere_cap, disc, align_y
import textures as TX
from noise import spectral

YELLOW = (0.86, 0.6, 0.07)
ORANGE = (0.8, 0.26, 0.03)

# rig constants (local frame)
FOOT = {sx: np.array([sx * 0.0078, 0.0, -0.001]) for sx in (-1, 1)}
HIP = {sx: np.array([sx * 0.0078, 0.0135, -0.001]) for sx in (-1, 1)}
LEG = 0.0111                      # spring rest length, hip down to the foot plate top
BODY_C = np.array([0.0, 0.0285, -0.001])
HEAD_C = np.array([0.0, 0.0455, 0.0095])
HEAD_R = 0.015
KEY_BASE = np.array([0.0, 0.042, -0.013])
KEY_LOBE_Y = 0.022               # lobe centre above the key base
KEY_LOBE_R = 0.0066              # lobe centre from the shaft axis
KEY_LOBE_H = 0.0052              # lobe half height
WING_HINGE = {sx: np.array([sx * 0.0172, 0.0335, 0.004]) for sx in (-1, 1)}
BEAK_AT = None                   # filled below


def body_print(w=1024, h=512):
    """Egg body litho: warm yellow, a cream belly, rows of printed feather scallops, a soft orange blush low down.
    u runs round the body (u=0.25 is the front, +Z), v from the bottom pole to the top."""
    y, x = np.mgrid[0:h, 0:w]
    u = (x + 0.5) / w; v = (y + 0.5) / h
    col = np.ones((h, w, 3)) * np.array(YELLOW)
    px = 1.5 / w
    # belly: cream oval on the front
    du = np.angle(np.exp(1j * (u - 0.75) * 2 * math.pi)) / (2 * math.pi)
    bel = np.sqrt((du / 0.13) ** 2 + ((v - 0.36) / 0.2) ** 2)
    m = TX.smooth_step(1.05, 0.9, bel)[..., None]
    col = col * (1 - m) + np.array([0.9, 0.8, 0.52]) * m
    # scallops: offset rows of arcs, skipped on the belly
    rows = 9; cols = 20
    rv = v * rows; ri = np.floor(rv); fv = rv - ri
    cu = u * cols + 0.5 * (ri % 2); fu = cu - np.floor(cu) - 0.5
    d = np.sqrt((fu * 1.0) ** 2 + ((fv - 1.0) * 0.9) ** 2)
    arc = TX.aa(np.abs(d - 0.5) - 0.035, px * cols) * (fv > 0.35) * (bel > 1.1) * (v > 0.2) * (v < 0.9)
    col = col * (1 - 0.75 * arc[..., None]) + np.array([0.62, 0.3, 0.03]) * 0.75 * arc[..., None]
    # blush low on the body and a darker printed band at the very bottom
    low = TX.smooth_step(0.3, 0.05, v)[..., None]
    col = col * (1 - 0.5 * low) + np.array([0.82, 0.38, 0.04]) * 0.5 * low
    grain = spectral(h, 1.0, seed=12, fmin=40); grain = np.tile(grain, (1, w // h))
    col *= (1 + 0.035 * grain[..., None])
    return np.clip(col, 0, 1)


def eye_print(n=512, look=(0.1, 0.1)):
    """Chick eye: cream white, a big brown-black pupil, two printed catchlights."""
    u, v = TX.disc_coords(n)
    px = 2.5 / n
    col = np.ones((n, n, 3)) * np.array([0.93, 0.9, 0.82])
    r = np.sqrt(u * u + v * v)
    ink = lambda mask, c: col.__setitem__(slice(None), col * (1 - mask[..., None]) + np.asarray(c) * mask[..., None])
    ink(TX.aa(-(r - 0.9), px), (0.05, 0.04, 0.04))
    iu = u - look[0]; iv = v - look[1]; ir = np.sqrt(iu ** 2 + iv ** 2)
    ink(TX.aa(ir - 0.62, px), (0.2, 0.09, 0.03))
    ink(TX.aa(ir - 0.52, px), (0.015, 0.012, 0.012))
    ink(TX.aa(np.sqrt((iu + 0.2) ** 2 + (iv - 0.22) ** 2) - 0.17, px), (0.98, 0.97, 0.93))
    ink(TX.aa(np.sqrt((iu - 0.22) ** 2 + (iv + 0.24) ** 2) - 0.07, px), (0.9, 0.88, 0.85))
    return np.clip(col, 0, 1)


def key_mesh():
    """Butterfly key, shaft along +Y from the origin, wing in the XY plane."""
    shaft = tube([[0, 0, 0], [0, KEY_LOBE_Y - 0.003, 0]], 0.0012, segs=20)
    collar = revolve([(0, 0), (0.0028, 0), (0.003, 0.0012), (0.0022, 0.0026), (0, 0.0026)], segs=32)
    hub = sphere(0.0024, 24, 12, scale=(1.0, 1.25, 0.9)).xf(T(0, KEY_LOBE_Y, 0))
    lobes = [superellipsoid((0.0058, KEY_LOBE_H, 0.0008), e=0.6, segs=48, rings=24).xf(T(s * KEY_LOBE_R, KEY_LOBE_Y, 0))
             for s in (-1, 1)]
    return merge([shaft, collar, hub] + lobes)


def spring_leg(turns=4.5, R=0.0027, r=0.00055):
    """Coil spring hanging from the origin (hip) down to y=-LEG; scaled along Y to squash and stretch."""
    t = np.linspace(0, 1, int(turns * 28) + 1)
    a = t * turns * 2 * math.pi
    rr = R * (1 - 0.25 * np.clip((np.abs(t - 0.5) - 0.4) / 0.1, 0, 1))        # close the end coils a little
    path = np.c_[rr * np.cos(a), -LEG * t, rr * np.sin(a)]
    return tube(path, r, segs=10)


def foot_mesh():
    """Three-toed tin foot plate, toes forward, heel at the origin; 2.4 mm thick, flat sole on y=0."""
    toes = []
    for ang, L in ((-0.5, 0.0085), (0.0, 0.0105), (0.5, 0.0085)):
        toes.append(rounded_box((0.0042, 0.0024, L), 0.0011, seg=5).xf(Ry(ang) @ T(0, 0.0012, L / 2 - 0.001)))
    heel = rounded_box((0.0064, 0.0024, 0.0064), 0.0011, seg=5).xf(T(0, 0.0012, -0.0005))
    return merge(toes + [heel])


def wing_mesh(sx):
    """Hinged tin wing: a shallow shell hanging from the hinge (origin) down and back along the body side."""
    w = sphere(1.0, 48, 24, scale=(0.0016, 0.0085, 0.0115))
    # teardrop: narrow toward the back tip
    p = w.p.copy(); k = np.clip((-p[:, 2] / 0.0115), 0, 1)
    p[:, 1] *= (1 - 0.45 * k ** 2); w.p = p
    from mesh import recompute_normals
    w = recompute_normals(w)
    return w.xf(T(sx * 0.0008, -0.0078, -0.0055) @ Rx(0.25))


def eye_frame(sx, yaw=0.54, pitch=0.16):
    """Frame on the head (head-centre coordinates) whose +Y is the eye's outward axis."""
    d = np.array([math.sin(sx * yaw) * math.cos(pitch), math.sin(pitch), math.cos(sx * yaw) * math.cos(pitch)])
    return align_y(d * (HEAD_R + 0.0004), d, hint=(0, -1, 0)), d


EYE_R = 0.0052
LID_R, LID_r, LID_C = 0.0070, 0.0052, -0.00476      # lid sphere radius, cap radius, centre below the eye plane
LID_OPEN = 1.5


def parts():
    """{name: (mesh, material, wear, group)}. Groups: body, head (head-centre origin), and single movers."""
    P = {}
    body = sphere(1.0, 160, 80, scale=(0.0182, 0.0168, 0.0208))
    p = body.p.copy(); k = np.clip(-p[:, 2] / 0.0208, 0, 1)                  # lift and narrow the tail end
    p[:, 1] += 0.0035 * k ** 2; p[:, 0] *= (1 - 0.18 * k ** 2); body.p = p
    from mesh import recompute_normals
    body = recompute_normals(body)
    P["body"] = (body.xf(T(*BODY_C)), "p_body", (0.004, 0.0), "body")
    tail = rounded_box((0.011, 0.0016, 0.012), 0.0007, seg=4).xf(T(0, 0.036, -0.0205) @ Rx(-0.95) @ T(0, 0, -0.003))
    P["tail"] = (tail, "p_yellow", (0.004, 0.0), "body")
    # hip sockets: small tin cups under the body so the springs have something to sit in
    cups = [revolve([(0.0036, -0.0012), (0.0040, 0.0), (0.0034, 0.0022), (0.0, 0.0024)], segs=32).xf(T(*(HIP[sx] + [0, -0.0018, 0])))
            for sx in (-1, 1)]
    P["cups"] = (merge(cups), "tin", None, "body")
    # head (origin = head centre)
    P["head"] = (sphere(HEAD_R, 160, 80), "p_yellow", (0.003, 0.0), "head")
    crest = [sphere(r, 24, 12, scale=(0.8, 1.15, 1.0)).xf(T(0, HEAD_R * math.cos(a) + r * 0.45, HEAD_R * math.sin(a)))
             for a, r in ((0.78, 0.0026), (0.42, 0.0033), (0.04, 0.0027))]
    P["crest"] = (merge(crest), "redbead", None, "head")
    bez, domes = [], []
    for sx in (-1, 1):
        M, d = eye_frame(sx)
        bez.append(revolve([(EYE_R + 0.0001, -0.0006), (EYE_R + 0.0003, 0.0008), (EYE_R + 0.0011, 0.0011), (EYE_R + 0.0018, 0.0004),
                            (EYE_R + 0.0021, -0.0012), (EYE_R + 0.0019, -0.0036), (EYE_R + 0.0001, -0.0036)], segs=64).xf(M))
        domes.append(hemisphere_cap(EYE_R + 0.0001, 0.0023, 64, 14).xf(M @ T(0, 0.0002, 0)))
        dm = disc(EYE_R + 0.0002, 64, y=0.0)
        dm.uv = np.c_[0.5 + dm.p[:, 0] / (2 * EYE_R), 0.5 + dm.p[:, 2] / (2 * EYE_R)].astype(np.float32)
        P["eye%d" % sx] = (dm, "p_eye", None, "eye%d" % sx)      # own node: rotating the print moves the gaze
        # eyelid: a tin shell just under the glass, on a sphere whose centre is inside the head; rolled up it hides in the head
        lid = hemisphere_cap(LID_r, LID_R - math.sqrt(LID_R ** 2 - LID_r ** 2), 48, 12).xf(T(0, math.sqrt(LID_R ** 2 - LID_r ** 2), 0))
        P["lid%d" % sx] = (lid, "p_yellow", (0.001, 0.0), "lid%d" % sx)       # origin = the lid sphere's centre
    P["bezels"] = (merge(bez), "chrome", None, "head")
    P["domes"] = (merge(domes), "glass", None, "head")
    # beak: upper and lower halves hinged at the base (origin = hinge, pointing +Z)
    def half(up):
        prof = [(0.0, -0.004)] + [(0.0040 * math.sqrt(max(1 - (max(t, 0.0) / 0.0115) ** 1.6, 0)), t) for t in np.linspace(-0.004, 0.0115, 22)]
        m = revolve(prof, segs=48).xf(Rx(math.pi / 2))                # axis to +Z
        p = m.p.copy()
        keep = p[:, 1] >= 0 if up else p[:, 1] <= 0
        p[:, 1] = np.where(keep, p[:, 1] * (0.78 if up else 0.5), 0.0)  # flatten the other half into the bite plane
        m.p = p
        from mesh import recompute_normals
        return recompute_normals(m)
    P["beak_up"] = (half(True), "p_orange", (0.003, 0.0), "beak_up")
    P["beak_lo"] = (half(False), "p_orange", (0.003, 0.0), "beak_lo")
    for sx in (-1, 1):
        P["wing%d" % sx] = (wing_mesh(sx), "p_yellow", (0.004, 0.0), "wing%d" % sx)
        P["leg%d" % sx] = (spring_leg(), "tin", None, "leg%d" % sx)
        P["foot%d" % sx] = (foot_mesh().xf(Ry(sx * 0.2)), "p_orange", (0.004, 0.0), "foot%d" % sx)
    P["key"] = (key_mesh(), "brass", None, "key")
    return P


BEAK_DIR = np.array([0.0, -math.sin(0.42), math.cos(0.42)])
BEAK_AT = BEAK_DIR * (HEAD_R - 0.0015)          # hinge, in head-centre coordinates
BEAK_LEN = 0.0115


def materials(sc):
    sc.image("p_body", save_rgb("peep_body", body_print()))
    sc.image("yellow2", plain("yellow2", YELLOW)); sc.image("orange", plain("orange", ORANGE))
    sc.paint_mat("p_body", "p_body", paint_rough=0.3, coat=0.55, wear_amount=1.4, grime_amount=0.0)
    sc.paint_mat("p_yellow", "yellow2", paint_rough=0.3, coat=0.55, wear_amount=1.6, grime_amount=0.0)
    sc.paint_mat("p_orange", "orange", paint_rough=0.32, coat=0.5, wear_amount=1.6, grime_amount=0.0)
