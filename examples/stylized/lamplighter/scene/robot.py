"""Pip, the lamplighter robot: a round tin body with one lantern eye, ball-jointed arms, telescoping legs.

Every part is a rigid mesh in its own local frame; the rig (anim.py) gives each part a world matrix per sample.
Local robot frame: body centre at origin, +Y up, +Z forward (toward the eye), +X to Pip's left.
"""
import math
import numpy as np
from mesh import Mesh, merge, T, S, Rx, Ry, Rz, chain, revolve, tube, sphere, torus, rounded_box, recompute_normals, grid_surface, catmull, fix_poles
from noise import Noise3

R = 0.15            # body radius
EGG = 1.04          # vertical stretch of the body
EYE_C = np.array([0.0, 0.025, 0.0])   # eye centre direction origin (on body)
EYE_DIR = np.array([0.0, 0.17, 1.0]); EYE_DIR = EYE_DIR / np.linalg.norm(EYE_DIR)
EYE_R = 0.072       # bezel radius
DOME_R = 0.066
EYE_D = 0.128       # distance from body centre to the eye-hole plane (hole radius ~0.075)
SHOULDER = np.array([0.142, -0.005, 0.0])
HIP = np.array([0.062, -0.118, 0.0])
UPPER = 0.07        # upper arm length (shoulder -> elbow)
FORE = 0.072        # forearm length (elbow -> wrist) with the telescope closed
FORE_EXT = 0.95     # how far the forearm telescope can extend
HAND_R = 0.032
LEG_MIN, LEG_REST, LEG_MAX = 0.03, 0.062, 0.2   # hip -> ankle length (telescoping)
FOOT = (0.05, 0.022, 0.07)   # foot half extents x, height, z (ellipsoid-ish)
ANKLE = 0.03        # ankle height above the sole
STAND_H = 0.118 + LEG_REST + ANKLE   # body centre height above ground when standing (hip drop + leg + ankle)

N3 = Noise3(11)


def eye_frame():
    """Matrix placing the eye's local frame (+Z out of the eye) on the body."""
    z = EYE_DIR; x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    m = np.eye(4); m[:3, 0] = x; m[:3, 1] = y; m[:3, 2] = z
    m[:3, 3] = z * EYE_D
    return m


def eye_basis():
    z = EYE_DIR; x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    return x, y, z


THETA0 = math.acos(EYE_D / R)     # polar angle of the eye-hole rim, measured from the eye axis


def body_point(U, V):
    """Body surface (before dents) for uv in the eye-axis parameterisation: u around the eye axis, v from the hole
    rim (0) to the back pole (1). Vertical egg stretch applied."""
    x, y, z = eye_basis()
    th = U * 2 * math.pi; ph = THETA0 + V * (math.pi - THETA0)
    P = (np.sin(ph) * np.cos(th))[..., None] * x + (np.sin(ph) * np.sin(th))[..., None] * y + np.cos(ph)[..., None] * z
    P = P * R
    P[..., 1] *= EGG
    return P


def body_mesh():
    """Egg body built around the eye axis so the eye hole is an exact circle; seam groove and hammered dents."""
    nu, nv = 192, 110
    m = grid_surface(lambda U, V: body_point(U, V), nu, nv, wrap_u=True)
    m = fix_poles(m, nv + 1, nu + 1)
    p = m.p.astype(np.float64)
    y = p[:, 1]
    groove = np.exp(-((y + 0.012) / 0.003) ** 2) * 0.0018
    rr = np.linalg.norm(p, axis=1, keepdims=True)
    p -= p / rr * groove[:, None]
    dent = N3.fbm(p * 40.0, octaves=3) * 0.0006
    p += p / rr * dent[:, None]
    m.p = p.astype(np.float32)
    m = recompute_normals(m)
    m = fix_poles(m, nv + 1, nu + 1)
    # seam normals (u = 0 and u = 1 columns are duplicates)
    n = m.n.reshape(nv + 1, nu + 1, 3); s = n[:, 0] + n[:, -1]; s /= np.linalg.norm(s, axis=1, keepdims=True) + 1e-12
    n[:, 0] = s; n[:, -1] = s; m.n = n.reshape(-1, 3)
    # outward normals check
    f = m.idx.reshape(-1, 3)
    if np.mean(np.sum(m.n[f[:, 0]] * m.p[f[:, 0]], 1)) < 0:
        m.n = -m.n
    fn = np.cross(m.p[f[:, 1]] - m.p[f[:, 0]], m.p[f[:, 2]] - m.p[f[:, 0]])
    if np.mean(np.sum(fn * m.p[f[:, 0]], 1)) < 0:
        m.idx = f[:, ::-1].reshape(-1)
    return m


def body_trim():
    """Copper equator band, rivets, hatch plate, chimney base. Rigid with the body."""
    parts = []
    parts.append(torus(R * 1.004, 0.0045, 160, 12).xf(T(0, -0.012, 0)))
    for k in range(24):
        a = 2 * math.pi * k / 24
        if abs(math.atan2(math.sin(a - math.pi / 2), math.cos(a - math.pi / 2))) < 0.5:
            continue  # leave space under the eye
        pos = np.array([math.cos(a), 0, -math.sin(a)]) * R * 1.0 + np.array([0, -0.024, 0])
        parts.append(sphere(0.0042, 16, 8).xf(T(*pos)))
    # back hatch: rounded square plate with four screws
    ht = rounded_box((0.075, 0.075, 0.006), 0.012, seg=3)
    hm = T(0, 0.02, -R * 0.985) @ Rx(0.12)
    parts.append(ht.xf(hm))
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(sphere(0.004, 12, 6).xf(hm @ T(sx * 0.027, sy * 0.027, -0.004)))
    # shoulder and hip sockets: small rings
    for sx in (-1, 1):
        sh = SHOULDER * np.array([sx, 1, 1])
        dirn = sh / np.linalg.norm(sh)
        parts.append(torus(0.026, 0.005, 32, 8).xf(T(*(sh * 0.985)) @ Rz(math.pi / 2)))
    return merge(parts)


def chimney():
    """Little lamp chimney on top of the head; its own part so it can spring."""
    prof = [(0.0, 0.0), (0.03, 0.0), (0.03, 0.006), (0.021, 0.012), (0.019, 0.05), (0.024, 0.056), (0.028, 0.062),
            (0.028, 0.068), (0.012, 0.072), (0.0, 0.074)]
    m = revolve(prof, segs=48, sub=2)
    return m


def eye_parts():
    """In the eye frame (+Z outwards): brass bezel, reflector dish, glass dome, the flame (pupil), the lid."""
    bezel = revolve([(EYE_R - 0.016, -0.004), (EYE_R + 0.004, -0.004), (EYE_R + 0.008, 0.004), (EYE_R + 0.006, 0.014),
                     (EYE_R - 0.004, 0.018), (EYE_R - 0.012, 0.012), (EYE_R - 0.016, 0.004)][::-1] + [(EYE_R - 0.016, -0.004)],
                    segs=128).xf(Rx(math.pi / 2))
    bezel = recompute_normals(bezel)
    # 8 tiny screws in the bezel
    screws = [sphere(0.0035, 12, 6).xf(T(math.cos(a) * (EYE_R + 0.002), math.sin(a) * (EYE_R + 0.002), 0.015))
              for a in np.linspace(0, 2 * math.pi, 8, endpoint=False) + 0.2]
    # reflector dish behind the flame (concave, polished)
    dish = revolve([(0.0, -0.048), (0.015, -0.0467), (0.03, -0.0428), (0.045, -0.0362), (0.058, -0.027), (0.068, -0.0165), (0.075, -0.006), (0.079, 0.002)], segs=128, sub=6).xf(Rx(math.pi / 2))
    dish.idx = dish.idx.reshape(-1, 3)[:, ::-1].reshape(-1); dish.n = -dish.n
    # glass dome: spherical cap
    capr = 0.08; h0 = math.sqrt(capr ** 2 - DOME_R ** 2)
    prof = []
    for a in np.linspace(0, math.asin(DOME_R / capr), 24):
        prof.append((capr * math.sin(a), capr * math.cos(a) - h0 + 0.006))
    dome = revolve(prof[::-1], segs=96).xf(Rx(math.pi / 2))
    dome.n = -dome.n * 0 + dome.n
    # make sure dome normals face outward (+Z-ish)
    f = dome.idx.reshape(-1, 3); pp = dome.p
    fn = np.cross(pp[f[:, 1]] - pp[f[:, 0]], pp[f[:, 2]] - pp[f[:, 0]])
    cen = np.array([0, 0, -h0 + 0.006])
    if np.mean(np.sum(fn * (pp[f[:, 0]] - cen), 1)) < 0:
        dome.idx = f[:, ::-1].reshape(-1)
    dome = recompute_normals(dome)
    # flame: teardrop of revolution, base at origin, pointing +Y in its own frame
    fl = revolve([(0.0, -0.012), (0.008, -0.009), (0.0105, -0.002), (0.0098, 0.008), (0.0068, 0.02), (0.0032, 0.032), (0.0, 0.042)], segs=48, sub=4)
    core = revolve([(0.0, -0.008), (0.0042, -0.006), (0.005, -0.001), (0.0035, 0.006), (0.0, 0.013)], segs=32, sub=3)
    wick = tube([[0, -0.03, 0], [0, -0.011, 0]], 0.0025, segs=12)
    # eyelid: hemispherical shell slightly larger than the dome, hinged on the eye's X axis; closed = covers +Z
    lid_r = 0.084
    def lid_fn(U, V):
        th = U * math.pi            # half shell: from +Y through +Z to -Y when closed... we model the upper half
        ph = V * math.pi * 0.5
        x = lid_r * np.cos(U * math.pi) * np.sin(ph * 0 + math.pi / 2) * 0
        return None
    # build shell as revolve around X: profile in (r, x) with r measured in YZ plane, half revolution
    shell = []
    nu, nv = 64, 48
    u = np.linspace(-1, 1, nu + 1)       # x across the eye, as sin
    v = np.linspace(0, math.pi * 0.5, nv + 1)   # angle from +Y toward +Z (upper lid covers top half when closed)
    U, V = np.meshgrid(u, v)
    rx = lid_r * U * 0.98
    rr = lid_r * np.sqrt(np.clip(1 - (U * 0.98) ** 2, 0, 1))
    P = np.stack([rx, rr * np.cos(V), rr * np.sin(V)], -1)
    lid_out = grid_surface(lambda a, b: P, nu, nv)
    lid_in = grid_surface(lambda a, b: P * 0.94, nu, nv)
    lid_in.idx = lid_in.idx.reshape(-1, 3)[:, ::-1].reshape(-1)
    lid_in = recompute_normals(lid_in)
    # orient outer normals outward
    f = lid_out.idx.reshape(-1, 3)
    if np.mean(np.sum(lid_out.n[f[:, 0]] * lid_out.p[f[:, 0]], 1)) < 0:
        lid_out.idx = f[:, ::-1].reshape(-1); lid_out = recompute_normals(lid_out)
    # rim strip joining outer and inner edge at V = pi/2 (the lid's leading edge)
    edge_o = P[-1]; edge_i = P[-1] * 0.94
    k = len(edge_o)
    rp = np.vstack([edge_o, edge_i])
    ri = []
    for j in range(k - 1):
        ri += [j, j + 1, k + j + 1, j, k + j + 1, k + j]
    rim = Mesh(rp, np.tile([0, -0.5, 1], (len(rp), 1)), np.zeros((len(rp), 2)), ri)
    rim = recompute_normals(rim)
    lid = merge([lid_out, lid_in, rim])
    lid = recompute_normals(lid)
    # hinge pins on both sides
    pins = [sphere(0.008, 16, 8).xf(T(s * lid_r * 0.99, 0, 0)) for s in (-1, 1)]
    # flame colour by height: a blue root, a white-gold body, an orange tip (used as emission colour)
    y = fl.p[:, 1].astype(np.float64)
    tcol = np.clip((y + 0.012) / 0.054, 0, 1)[:, None]
    blue = np.array([0.25, 0.4, 1.0]); gold = np.array([1.0, 0.78, 0.42]); tip = np.array([1.0, 0.42, 0.12])
    fl.col = np.where(tcol < 0.18, blue + (gold - blue) * (tcol / 0.18), gold + (tip - gold) * ((tcol - 0.18) / 0.82) ** 1.5).astype(np.float32)
    return {"bezel": merge([bezel] + screws), "dish": dish, "dome": dome, "flame": fl, "core": core, "wick": wick,
            "lid": lid, "pins": merge(pins)}


def arm_parts():
    ball = sphere(0.022, 32, 16)
    upper = tube([[0, 0, 0], [0, -UPPER, 0]], 0.0145, segs=24, radii=None)
    elbow = sphere(0.019, 32, 16)
    fore = revolve([(0.0, 0.0), (0.0155, 0.0), (0.0155, -0.006), (0.0145, -0.012), (0.0145, -0.05), (0.0165, -0.054),
                    (0.0165, -0.06), (0.0, -0.06)], segs=32)            # sleeve hanging from the elbow
    fpiston = tube([[0, 0, 0], [0, 1.0, 0]], 0.0105, segs=24)          # unit length; scaled to the visible extension
    # mitten hand: rounded paddle with a thumb, wrist at origin, fingers along -Y, palm facing +X (inward when hanging)
    hand = sphere(HAND_R, 48, 24, scale=(0.72, 1.0, 1.0)).xf(T(0, -HAND_R * 0.95, 0))
    thumb = sphere(0.013, 24, 12, scale=(1, 1.4, 1)).xf(T(0.012, -0.02, 0.022) @ Rx(-0.5))
    cuff = torus(0.0145, 0.0045, 32, 8)
    return {"ball": ball, "upper": upper, "elbow": elbow, "fore": fore, "fpiston": fpiston, "hand": merge([hand, thumb]), "cuff": cuff}


def leg_parts():
    """Telescoping leg: sleeve (fixed to the hip) + piston (fixed to the foot); foot with rubber sole."""
    sleeve = revolve([(0.0, 0.0), (0.02, 0.0), (0.021, -0.006), (0.021, -0.045), (0.018, -0.05), (0.0, -0.05)], segs=40)
    hipball = sphere(0.024, 32, 16)
    piston = tube([[0, 0.0, 0], [0, 1.0, 0]], 0.012, segs=24)    # unit length from the ankle upward; scaled per frame
    foot_top = sphere(1.0, 64, 32, scale=(FOOT[0], FOOT[1] * 2.0, FOOT[2]))
    p = foot_top.p.astype(np.float64)
    p[:, 1] = np.maximum(p[:, 1], 0.0)          # flat bottom at y = 0
    foot_top.p = p.astype(np.float32); foot_top = recompute_normals(foot_top)
    foot = foot_top.xf(T(0, 0, 0.012))
    sole = rounded_box((FOOT[0] * 1.92, 0.008, FOOT[2] * 1.92), 0.004, seg=2).xf(T(0, 0.004, 0.012))
    return {"sleeve": sleeve, "hipball": hipball, "piston": piston, "foot": foot, "sole": sole}


def wear_texture(n=2048):
    """Albedo/roughness for the body enamel in its spherical uv: chipped edges, scratches, soot near the chimney.
    Returns (albedo rgb linear, roughness, metalness) arrays (n/2 x n)."""
    h, w = n // 2, n
    u = (np.arange(w) + 0.5) / w; v = (np.arange(h) + 0.5) / h
    U, V = np.meshgrid(u, v)
    P = body_point(U, V) / R
    nz = Noise3(21)
    big = nz.fbm(P * 3.0, 4)
    mid = nz.fbm(P * 14.0 + 3, 4)
    fine = nz.fbm(P * 60.0 + 7, 3)
    # enamel: warm marigold with mottling
    enamel = np.array([0.74, 0.37, 0.06])
    alb = enamel[None, None, :] * (1 + 0.10 * big[..., None] + 0.05 * mid[..., None])
    # chips: where mid-frequency noise crosses a threshold, more toward the bottom and the equator band
    bottom = np.clip(-P[..., 1], 0, 1)
    band = np.exp(-((P[..., 1] + 0.08) / 0.12) ** 2)
    chip = (mid + 0.35 * fine + 0.45 * bottom + 0.3 * band) > 0.78
    steel = np.array([0.32, 0.31, 0.3])
    # primer ring around chips
    primer = ((mid + 0.35 * fine + 0.45 * bottom + 0.3 * band) > 0.7) & ~chip
    alb[primer] = np.array([0.35, 0.12, 0.06])
    alb[chip] = steel
    # scratches: thin streaks
    sc = nz.fbm(P * np.array([2.0, 40.0, 2.0]) + 11, 3)
    scratch = (np.abs(sc) < 0.012) & (fine > 0.1)
    alb[scratch] = alb[scratch] * 0.4 + steel * 0.6
    # soot and grime toward the top (chimney) and bottom
    soot = np.clip((P[..., 1] - 0.75) / 0.25, 0, 1) * (0.6 + 0.4 * big)
    grime = np.clip((-P[..., 1] - 0.3) / 0.7, 0, 1) * (0.5 + 0.5 * mid)
    alb *= (1 - 0.6 * soot[..., None]) * (1 - 0.45 * grime[..., None])
    rough = 0.32 + 0.12 * mid + 0.25 * grime + 0.2 * soot
    rough[chip] = 0.45
    rough[scratch] = 0.25
    metal = np.zeros_like(rough); metal[chip] = 1.0; metal[scratch] = 0.7
    return np.clip(alb, 0, 1), np.clip(rough, 0.05, 1), metal


def build_parts():
    """All rigid parts in their local frames with material names."""
    eye = eye_parts(); arm = arm_parts(); leg = leg_parts()
    parts = {
        "body": (body_mesh(), "enamel"),
        "trim": (body_trim(), "copper"),
        "chimney": (chimney(), "brass_dark"),
        "bezel": (eye["bezel"], "brass"),
        "dish": (eye["dish"], "reflector"),
        "dome": (eye["dome"], "eyeglass"),
        "flame": (eye["flame"], "flame"),
        "core": (eye["core"], "flamecore"),
        "wick": (eye["wick"], "steel_dark"),
        "lid": (eye["lid"], "lidmetal"),
        "pins": (eye["pins"], "brass"),
    }
    for s in ("L", "R"):
        parts["shoulder" + s] = (arm["ball"], "steel_dark")
        parts["upper" + s] = (arm["upper"], "steel")
        parts["elbow" + s] = (arm["elbow"], "steel_dark")
        parts["fore" + s] = (arm["fore"], "enamel_hand")
        parts["fpiston" + s] = (arm["fpiston"], "chrome")
        parts["hand" + s] = (arm["hand"], "enamel_hand")
        parts["cuff" + s] = (arm["cuff"], "copper")
        parts["hip" + s] = (leg["hipball"], "steel_dark")
        parts["sleeve" + s] = (leg["sleeve"], "enamel_hand")
        parts["piston" + s] = (leg["piston"], "chrome")
        parts["foot" + s] = (leg["foot"], "enamel_hand")
        parts["sole" + s] = (leg["sole"], "rubber")
    return parts
