"""Fit the BodyParts3D skeleton and skin to the MuJoCo humanoid's segments.

Reads assets/ and writes generated/buffers/anat.bin and anat.json.

BodyParts3D (c) The Database Center for Life Science, CC Attribution 4.0 International (see
CREDITS.md). The fitted meshes are derivatives of it: they are generated here and never stored
in the vork repository.

Every bone is assigned to one simulated body segment and placed by that segment's fit, an
affine map from the anatomical pose to the humanoid's rest pose (joint centre to joint centre,
with the humanoid's own segment lengths). Bones then follow their segment rigidly. Vertebrae
next to the two waist joints share two segments with a fixed weight per vertebra, so the spine
bends over a few vertebrae instead of snapping at one. The skin is weighted to segments by
distance to their bones, then smoothed over the surface.
"""
import json
import os
import re

import mujoco
import numpy as np
from scipy import sparse
import scipy.sparse.csgraph  # noqa: F401
from scipy.spatial import cKDTree

import bp3d
from paths import ASSETS, GENERATED

ROOT = ASSETS / "bodyparts3d"
OUT = GENERATED / "buffers"
os.makedirs(OUT, exist_ok=True)

A0 = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])   # BodyParts3D axes -> MuJoCo axes (x forward, y left, z up)


def to_vork(p):
    p = np.asarray(p, np.float64)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


# ---- the humanoid at rest -------------------------------------------------------------------
m = mujoco.MjModel.from_xml_path(str(ASSETS / "humanoid_mjx.xml"))
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
NB = m.nbody - 1
body_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)]
BODY = {n: i for i, n in enumerate(body_names)}
xpos = d.xpos[1:].copy()
xmat = d.xmat[1:].reshape(-1, 3, 3).copy()
JNT = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): (d.xanchor[j].copy(), d.xaxis[j].copy()) for j in range(1, m.njnt)}

# ---- anatomy ----------------------------------------------------------------------------------
parts = bp3d.load(ROOT, ["bone organ", "costal cartilage", "tooth", "intervertebral disk",
                         "manubrium", "body of sternum", "xiphoid process"])
bones = []
for fid, (name, V, F) in parts.items():
    bones.append({"id": fid, "name": name, "V": V @ A0.T, "F": F})
_, sV, sF = bp3d.read_obj(ROOT / "meshes" / "isa_BP3D_4.0_obj_99" / "FJ2810.obj")
sV = sV @ A0.T
# The skin element is a thin solid: an outer and an inner surface plus specks. Keep the outer one.
_e = np.concatenate([sF[:, [0, 1]], sF[:, [1, 2]], sF[:, [2, 0]]])
_g = sparse.coo_matrix((np.ones(len(_e)), (_e[:, 0], _e[:, 1])), shape=(len(sV), len(sV)))
_, _lab = sparse.csgraph.connected_components(_g, directed=False)
_outer = max(np.argsort(-np.bincount(_lab))[:2], key=lambda c: np.ptp(sV[_lab == c], axis=0).sum())
_keep = _lab == _outer
_remap = np.cumsum(_keep) - 1
sF = _remap[sF[_keep[sF].all(1)]]
sV = sV[_keep]


def side_of(b):
    n = b["name"].lower()
    if "left" in n:
        return "left"
    if "right" in n:
        return "right"
    return "left" if b["V"][:, 1].mean() > 0 else "right"


ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth"]


def spine_level(name):
    """Continuous index down the spine: C1=0 .. C7=6, T1=7 .. T12=18, L1=19 .. L5=23."""
    n = name.lower()
    if n == "atlas":
        return 0
    if n == "axis" or n.endswith("of axis"):
        return 1
    for region, base in (("cervical", -1), ("thoracic", 6), ("lumbar", 18)):
        if region in n:
            for i, o in enumerate(ORD):
                if re.search(rf"\b{o} {region}", n):
                    return base + i + 1
    return None


def classify(b):
    n = b["name"].lower()
    s = side_of(b)
    lvl = spine_level(b["name"])
    if "vertebra" in n or n in ("atlas", "axis") or "intervertebral" in n:
        if lvl is None:      # the unnamed disk sits below T12
            lvl = 18
        if "intervertebral" in n:
            lvl += 0.5
        return "spine", lvl
    if re.search(r"rib|costal|sternum|manubrium|xiphoid|clavicle|scapula", n):
        return "torso", None
    if re.search(r"sacrum|hip bone|coccyx", n):
        return "pelvis", None
    if "femur" in n:
        return f"thigh_{s}", None
    if re.search(r"tibia|fibula|patella", n):
        return f"shin_{s}", None
    if re.search(r"toe|foot|metatarsal|calcaneus|talus|cuboid|cuneiform", n):
        return f"foot_{s}", None
    if "humerus" in n:
        return f"upper_arm_{s}", None
    if re.search(r"radius|ulna", n):
        return f"lower_arm_{s}", None
    if re.search(r"finger|thumb|metacarpal|capitate|hamate|lunate|pisiform|scaphoid|trapezi|trapezoid|triquetral", n):
        return f"hand_{s}", None
    return "head", None      # skull, mandible, teeth, hyoid


for b in bones:
    b["seg"], b["level"] = classify(b)


def find(pattern, side=None):
    out = [b for b in bones if re.search(pattern, b["name"].lower()) and (side is None or side_of(b) == side)]
    assert out, pattern
    return out


def one(pattern, side=None):
    return find(pattern, side)[0]


def verts(pattern, side=None):
    return np.concatenate([b["V"] for b in find(pattern, side)])


def sphere_fit(p):
    A = np.c_[2 * p, np.ones(len(p))]
    sol, *_ = np.linalg.lstsq(A, (p * p).sum(1), rcond=None)
    return sol[:3], float(np.sqrt(sol[3] + sol[:3] @ sol[:3]))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---- landmarks in the anatomical pose (MuJoCo axes) ---------------------------------------------
L = {}
for s, sg in (("right", -1.0), ("left", 1.0)):
    fem = one("femur", s)["V"]
    top = fem[fem[:, 2] > fem[:, 2].max() - 0.055]
    med = top[np.abs(top[:, 1]) < np.quantile(np.abs(top[:, 1]), 0.45)]
    c, r = sphere_fit(med)
    L[f"hip_{s}"] = c if 0.018 < r < 0.032 else med.mean(0)
    tib = one("tibia", s)["V"]
    L[f"knee_{s}"] = 0.5 * (fem[fem[:, 2] < fem[:, 2].min() + 0.03].mean(0) + tib[tib[:, 2] > tib[:, 2].max() - 0.02].mean(0))
    L[f"ankle_{s}"] = one("talus", s)["V"].mean(0)
    hum = one("humerus", s)["V"]
    htop = hum[hum[:, 2] > hum[:, 2].max() - 0.045]
    c, r = sphere_fit(htop)
    L[f"shoulder_{s}"] = c if 0.017 < r < 0.03 else htop.mean(0)
    dist = hum[hum[:, 2] < hum[:, 2].min() + 0.025]
    L[f"elbow_{s}"] = dist.mean(0)
    _, _, vt = np.linalg.svd(dist - dist.mean(0), full_matrices=False)
    L[f"elbow_axis_{s}"] = vt[0]
    L[f"palm_{s}"] = verts(r"(second|third|fourth|fifth) metacarpal", s).mean(0)
hip_mid = 0.5 * (L["hip_right"] + L["hip_left"])
sh_mid = 0.5 * (L["shoulder_right"] + L["shoulder_left"])
print({k: np.round(v, 3).tolist() for k, v in L.items()})

# ---- segment fits: 4x4 affine maps, anatomical pose -> humanoid rest pose ---------------------
FIT = {}


def affine(lin, src, dst):
    M = np.eye(4)
    M[:3, :3] = lin
    M[:3, 3] = np.asarray(dst) - lin @ np.asarray(src)
    return M


def apply(M, p):
    return p @ M[:3, :3].T + M[:3, 3]


hip_m = 0.5 * (xpos[BODY["thigh_right"]] + xpos[BODY["thigh_left"]])
sh_m = 0.5 * (xpos[BODY["upper_arm_right"]] + xpos[BODY["upper_arm_left"]])
sz = (sh_m[2] - hip_m[2]) / (sh_mid[2] - hip_mid[2])
sy_sh = xpos[BODY["upper_arm_left"]][1] / L["shoulder_left"][1]
sy_hip = xpos[BODY["thigh_left"]][1] / L["hip_left"][1]
print("trunk scales: height", round(sz, 3), "shoulder width", round(sy_sh, 3), "hip width", round(sy_hip, 3))
# trunk: one height scale, so the spine stays continuous; widths differ between shoulders and hips
FIT["torso"] = affine(np.diag([1.0, sy_sh, sz]), hip_mid, hip_m + [sh_m[0] - hip_m[0] - (sh_mid[0] - hip_mid[0]), 0, 0])
FIT["head"] = FIT["torso"]
FIT["pelvis"] = affine(np.diag([1.0, sy_hip, sz]), hip_mid, hip_m)
FIT["waist_lower"] = affine(np.diag([1.0, 0.5 * (sy_sh + sy_hip), sz]), hip_mid, 0.5 * (FIT["torso"][:3, 3] + FIT["pelvis"][:3, 3]) + np.diag([1.0, 0.5 * (sy_sh + sy_hip), sz]) @ hip_mid)
# keep the spine on one line front to back: use the torso's offset for every trunk segment
for k in ("pelvis", "waist_lower"):
    FIT[k][0, 3] = FIT["torso"][0, 3]


def rot_between(a, b):
    a, b = unit(a), unit(b)
    v, c = np.cross(a, b), a @ b
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def limb(src0, src1, dst0, dst1, R=None, radial=None):
    ua = unit(src1 - src0)
    s_ax = np.linalg.norm(dst1 - dst0) / np.linalg.norm(src1 - src0)
    s_r = radial if radial is not None else np.sqrt(s_ax)
    S = s_r * np.eye(3) + (s_ax - s_r) * np.outer(ua, ua)
    if R is None:
        R = rot_between(ua, dst1 - dst0)
    return affine(R @ S, src0, dst0)


FOOT_SCALE = 0.90
for s, sg in (("right", -1.0), ("left", 1.0)):
    # foot: find the sole plane of the pointed anatomical foot and lay it on the floor
    cal = one("calcaneus", s)["V"]
    mt1, mt5 = one("first metatarsal", s)["V"], one("fifth metatarsal", s)["V"]
    toes = verts(r"toe", s)
    tal = L[f"ankle_{s}"]
    fwd0 = unit(verts(r"second metatarsal", s).mean(0) - cal.mean(0))
    down = unit(np.cross(mt1.mean(0) - cal.mean(0), mt5.mean(0) - cal.mean(0)))
    if down @ (cal.mean(0) - tal) < 0:
        down = -down
    for _ in range(3):
        heel = cal[np.argmax(cal @ down)]
        fore = np.concatenate([mt1, mt5, verts(r"metatarsal", s)])
        ahead = fore[(fore - cal.mean(0)) @ fwd0 > 0.6 * ((fore - cal.mean(0)) @ fwd0).max()]
        inner = ahead[np.argsort(ahead @ down)[-40:]]
        a_pt = inner[np.argmax(inner[:, 1] * sg)]       # outer side
        b_pt = inner[np.argmin(inner[:, 1] * sg)]       # inner side
        nrm = unit(np.cross(a_pt - heel, b_pt - heel))
        down = nrm if nrm @ down > 0 else -nrm
    fwd = unit(fwd0 - down * (fwd0 @ down))
    lat = np.cross(down, fwd)                            # completes a right-handed (fwd, lat, down) frame
    Fa = np.stack([fwd, lat, down], 1)
    toe_out = np.deg2rad(5.0) * -sg                      # the humanoid's foot capsules splay a little
    Fm = np.stack([[np.cos(toe_out), np.sin(toe_out), 0], [np.sin(toe_out), -np.cos(toe_out), 0], [0, 0, -1.0]], 1)
    R = Fm @ Fa.T
    if np.linalg.det(R) < 0:
        Fm[:, 1] *= -1
        R = Fm @ Fa.T
    lin = R * FOOT_SCALE
    ankle_xy = JNT[f"ankle_y_{s}"][0]
    Mf = affine(lin, tal, [ankle_xy[0], ankle_xy[1], 0.0])
    L[f"foot_support_{s}"] = (heel, down)
    FIT[f"foot_{s}"] = Mf                                # height set below from the skin's sole
    FIT[f"upper_arm_{s}"] = None

# ---- skin weights ---------------------------------------------------------------------------
print("skin weights ...", flush=True)
seg_pts = {n: [] for n in body_names}
for b in bones:
    if b["seg"] == "spine":
        lvl = b["level"]
        seg = "head" if lvl < 7 else "torso" if lvl < 19 else "waist_lower" if lvl < 22.5 else "pelvis"
    else:
        seg = b["seg"]
    seg_pts[seg].append(b["V"])
dist = np.full((len(sV), NB), 1e3)
for n, pts in seg_pts.items():
    if pts:
        dist[:, BODY[n]] = cKDTree(np.concatenate(pts)).query(sV)[0]
ii = np.concatenate([sF[:, [0, 1]], sF[:, [1, 2]], sF[:, [2, 0]]])
Adj = sparse.coo_matrix((np.ones(len(ii) * 2), (np.r_[ii[:, 0], ii[:, 1]], np.r_[ii[:, 1], ii[:, 0]])), shape=(len(sV), len(sV))).tocsr()
Adj.data[:] = 1
# A hanging hand is nearer to the hip's skin than the hip bone is. Only skin that is connected,
# over the surface, to the limb itself may follow that limb.
hard = dist.argmin(1)
for s in ("right", "left"):
    for chain in ([f"upper_arm_{s}", f"lower_arm_{s}", f"hand_{s}"], [f"thigh_{s}", f"shin_{s}", f"foot_{s}"]):
        ids = [BODY[c] for c in chain]
        mask = np.isin(hard, ids)
        idx = np.flatnonzero(mask)
        _, lab = sparse.csgraph.connected_components(Adj[idx][:, idx], directed=False)
        keep = np.zeros(len(sV), bool)
        keep[idx[lab == np.bincount(lab).argmax()]] = True
        for _ in range(10):                      # let the blend reach a little past the limb's root
            keep = keep | (Adj @ keep > 0)
        for i in ids:
            dist[~keep, i] = 1e3
W = np.exp(-np.maximum(dist - dist.min(1, keepdims=True), 0) / 0.012)
W /= W.sum(1, keepdims=True)
deg = np.asarray(Adj.sum(1)).ravel()
Dinv = sparse.diags(1.0 / np.maximum(deg, 1))
for _ in range(40):
    W = 0.5 * W + 0.5 * (Dinv @ (Adj @ W))
W /= W.sum(1, keepdims=True)

# neutral lower trunk: relax the surface between the legs to a smooth patch
sel = (np.abs(sV[:, 1]) < 0.055) & (sV[:, 2] > hip_mid[2] - 0.17) & (sV[:, 2] < hip_mid[2] + 0.03) & (sV[:, 0] > hip_mid[0] - 0.01)
P = sV.copy()
for _ in range(400):
    P[sel] = (Dinv @ (Adj @ P))[sel]
sV = P

# ---- finish the limb fits ---------------------------------------------------------------------
for s, sg in (("right", -1.0), ("left", 1.0)):
    # sole height: the skin under the heel and forefoot rests on the floor
    Mf = FIT[f"foot_{s}"]
    foot_skin = apply(Mf, sV[W[:, BODY[f"foot_{s}"]] > 0.9])
    Mf[2, 3] -= np.quantile(foot_skin[:, 2], 0.01)
    ankle_t = apply(Mf, L[f"ankle_{s}"][None])[0]
    hip_t, knee_t = xpos[BODY[f"thigh_{s}"]], JNT[f"knee_{s}"][0]
    FIT[f"thigh_{s}"] = limb(L[f"hip_{s}"], L[f"knee_{s}"], hip_t, knee_t)
    FIT[f"shin_{s}"] = limb(L[f"knee_{s}"], L[f"ankle_{s}"], knee_t, ankle_t)
    print(s, "ankle lands at", np.round(ankle_t, 3), "(humanoid ankle joints at z 0.107 and 0.067)")
    sh_t, el_t, hand_t = xpos[BODY[f"upper_arm_{s}"]], xpos[BODY[f"lower_arm_{s}"]], xpos[BODY[f"hand_{s}"]]
    um, fm = unit(el_t - sh_t), unit(hand_t - el_t)
    em = unit(np.cross(um, fm))                          # the humanoid's elbow axis
    ua = unit(L[f"elbow_{s}"] - L[f"shoulder_{s}"])
    ea = L[f"elbow_axis_{s}"]
    want = np.cross(ua, [1.0, 0, 0])                     # flexion carries the forearm forward
    ea = ea if ea @ want > 0 else -ea
    ea = unit(ea - ua * (ea @ ua))

    def frame(u, e):
        e = unit(e - u * (e @ u))
        return np.stack([u, e, np.cross(u, e)], 1)
    R_up = frame(um, em) @ frame(ua, ea).T
    FIT[f"upper_arm_{s}"] = limb(L[f"shoulder_{s}"], L[f"elbow_{s}"], sh_t, el_t, R=R_up)
    fa = unit(L[f"palm_{s}"] - L[f"elbow_{s}"])
    R_lo = frame(fm, em) @ frame(fa, ea).T
    FIT[f"lower_arm_{s}"] = limb(L[f"elbow_{s}"], L[f"palm_{s}"], el_t, hand_t, R=R_lo)
    FIT[f"hand_{s}"] = FIT[f"lower_arm_{s}"]

fits = np.stack([FIT[n] for n in body_names])


# ---- meshes in the rest pose -------------------------------------------------------------------
def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)


def outward(V, F):
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum()
    return F if vol > 0 else F[:, ::-1]


def top4(w):
    idx = np.argsort(-w, axis=1)[:, :4]
    ww = np.take_along_axis(w, idx, 1)
    ww[ww < 0.02] = 0
    ww /= ww.sum(1, keepdims=True)
    return idx.astype(np.uint32), ww.astype(np.float32)


sJ, sW = top4(W)
skin_rest = np.zeros_like(sV)
for k in range(4):
    Mk = fits[sJ[:, k]]
    skin_rest += sW[:, k:k + 1] * (np.einsum("nij,nj->ni", Mk[:, :3, :3], sV) + Mk[:, :3, 3])
sF = outward(skin_rest, sF)

SPINE_BLEND = {17: ("torso", "waist_lower", 0.15), 17.5: ("torso", "waist_lower", 0.25), 18: ("torso", "waist_lower", 0.38),
               18.5: ("torso", "waist_lower", 0.5), 19: ("torso", "waist_lower", 0.62), 19.5: ("torso", "waist_lower", 0.75),
               20: ("torso", "waist_lower", 0.86),
               21: ("waist_lower", "pelvis", 0.2), 21.5: ("waist_lower", "pelvis", 0.35), 22: ("waist_lower", "pelvis", 0.5),
               22.5: ("waist_lower", "pelvis", 0.65), 23: ("waist_lower", "pelvis", 0.8), 23.5: ("waist_lower", "pelvis", 0.9)}
bv, bn, bf, bJ, bW = [], [], [], [], []
base = 0
for b in bones:
    if b["seg"] == "spine":
        lvl = b["level"]
        V = apply(FIT["torso"], b["V"])
        if lvl in SPINE_BLEND:
            p, c, w = SPINE_BLEND[lvl]
            jw = ([BODY[p], BODY[c], 0, 0], [1 - w, w, 0, 0])
        else:
            seg = "head" if lvl < 7 else "torso" if lvl < 17 else "waist_lower" if lvl < 21 else "pelvis"
            jw = ([BODY[seg], 0, 0, 0], [1, 0, 0, 0])
    else:
        V = apply(FIT[b["seg"]], b["V"])
        jw = ([BODY[b["seg"]], 0, 0, 0], [1, 0, 0, 0])
    F = outward(V, b["F"])
    bv.append(V); bn.append(vertex_normals(V, F)); bf.append(F + base)
    bJ.append(np.tile(jw[0], (len(V), 1))); bW.append(np.tile(jw[1], (len(V), 1)))
    base += len(V)
bv, bn, bf, bJ, bW = map(np.concatenate, (bv, bn, bf, bJ, bW))
print("skin", len(skin_rest), "verts; skeleton", len(bv), "verts in", len(bones), "pieces", flush=True)
print("rest bounds skin", np.round(skin_rest.min(0), 3), np.round(skin_rest.max(0), 3))

# ---- write ----------------------------------------------------------------------------------
blob = open(os.path.join(OUT, "anat.bin"), "wb")
buffers, geometry = {}, {}


def put(name, arr, ty):
    arr = np.ascontiguousarray(arr)
    buffers[name] = {"type": ty, "file": "buffers/anat.bin", "offset": blob.tell(), "count": len(arr)}
    blob.write(arr.tobytes())
    blob.write(b"\0" * ((-blob.tell()) % 4))
    return name


def put_mesh(name, V, N, F, Jn, Wt):
    geometry[name] = {"attributes": {"POSITION": put(name + "_p", to_vork(V).astype(np.float32), "vec3"),
                                     "NORMAL": put(name + "_n", to_vork(N).astype(np.float32), "vec3"),
                                     "JOINTS_0": put(name + "_j", np.asarray(Jn, np.uint32), "uvec4"),
                                     "WEIGHTS_0": put(name + "_w", np.asarray(Wt, np.float32), "vec4")},
                      "indices": put(name + "_i", F.astype(np.uint32).reshape(-1), "u32")}


# The skin is bound in the anatomical pose: its bind matrices carry each segment's fit, so the
# surface is blended once, from the scanned pose straight to the current pose. Binding it in the
# humanoid's rest pose (hands raised) would blend it twice across the shoulder.
put_mesh("skin", sV, vertex_normals(sV, sF), sF, sJ, sW)
put_mesh("skeleton", bv, bn, bf, bJ, bW)
C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
ibm = []
for b in range(NB):
    M = np.eye(4)
    M[:3, :3] = C @ xmat[b] @ C.T
    M[:3, 3] = to_vork(xpos[b])
    ibm.append(np.linalg.inv(M).T.reshape(-1))
put("bind", np.array(ibm, np.float32), "mat4")
C4 = np.eye(4)
C4[:3, :3] = C
ibm_skin = []
for b in range(NB):
    T = np.eye(4)
    T[:3, :3] = xmat[b]
    T[:3, 3] = xpos[b]
    ibm_skin.append((C4 @ np.linalg.inv(T) @ fits[b] @ C4.T).T.reshape(-1))
put("bind_skin", np.array(ibm_skin, np.float32), "mat4")
blob.close()

meta = {"buffers": buffers, "geometry": geometry, "bodies": body_names,
        "counts": {"skin_tris": int(len(sF)), "bone_tris": int(len(bf))}}
json.dump(meta, open(os.path.join(OUT, "anat.json"), "w"))
print(json.dumps(meta["counts"]))
