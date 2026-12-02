"""Shared builders for the Toro short: kits (geometry + materials in one .bin), image writers, mesh checks, maths.

Everything is generated; nothing is downloaded. vork renders; this only writes files into ../generated.
"""
import json, math, os
import numpy as np
from PIL import Image
from mesh import Mesh, Blob, merge, weld, recompute_normals
from noise import lin2srgb, to_u8

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.normpath(os.path.join(HERE, '..', 'generated'))
TEX = os.path.join(BUILD, 'tex')
os.makedirs(TEX, exist_ok=True)
FPS = 24


# ------------------------------------------------------------------ maths
def ss(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def Rx(a):
    c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def quat(m):
    w = math.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    if w > 1e-4:
        return np.array([(m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w), w])
    i = int(np.argmax(np.diag(m))); j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(0.0, 1 + m[i, i] - m[j, j] - m[k, k])) * 2
    q = np.zeros(4); q[i] = s / 4; q[j] = (m[j, i] + m[i, j]) / s; q[k] = (m[k, i] + m[i, k]) / s; q[3] = (m[k, j] - m[j, k]) / s
    return q


def rot_from_to(a, b):
    a = np.asarray(a, float) / np.linalg.norm(a); b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b)); s = np.linalg.norm(v)
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def spring(drive, dt, f=4.0, z=0.25, x0=None):
    """Damped spring response x'' = w^2 (drive - x) - 2 z w x' (semi-implicit Euler), starting at rest on the drive."""
    w = 2 * math.pi * f; drive = np.asarray(drive, float)
    x = np.array(drive[0] if x0 is None else x0, float); v = x * 0
    out = np.empty_like(drive)
    for i, d in enumerate(drive):
        a = w * w * (d - x) - 2 * z * w * v
        v = v + a * dt; x = x + v * dt
        out[i] = x
    return out


# ------------------------------------------------------------------ mesh checks
def signed_volume(m):
    p = m.p.astype(np.float64); f = m.idx.reshape(-1, 3)
    return float(np.einsum('ij,ij->i', p[f[:, 0]], np.cross(p[f[:, 1]], p[f[:, 2]])).sum() / 6.0)


def closed_out(m, smooth=True):
    """Weld and make the winding face outward (positive volume)."""
    w = weld(m, 1e-7)
    if signed_volume(w) < 0:
        w.idx = w.idx.reshape(-1, 3)[:, ::-1].reshape(-1).copy()
    if smooth:
        w = recompute_normals(w)
    return w


def face_out(m, centre=(0, 0, 0), axis_y=True):
    """Orient an open shell so its normals point away from the centre (or from the Y axis)."""
    c = m.p - np.asarray(centre, np.float32)
    if axis_y:
        c = c.copy(); c[:, 1] = 0
    if (m.n * c).sum() < 0:
        m = m.copy(); m.idx = m.idx.reshape(-1, 3)[:, ::-1].reshape(-1).copy(); m.n = -m.n
    return m


# ------------------------------------------------------------------ images
def save_rgb(name, lin, srgb=True):
    a = lin2srgb(np.clip(lin, 0, 1)) if srgb else np.clip(lin, 0, 1)
    Image.fromarray(to_u8(a)).save(os.path.join(TEX, name))


def save_gray(name, x):
    Image.fromarray(to_u8(np.clip(x, 0, 1))).save(os.path.join(TEX, name))


def save_hdr(name, rgb):
    rgb = np.asarray(rgb, np.float32)
    h, w, _ = rgb.shape
    m = rgb.max(-1)
    e = np.ceil(np.log2(np.maximum(m, 1e-32)))
    sc = np.where(m > 1e-32, 256.0 / np.exp2(e), 0)
    rgbe = np.zeros((h, w, 4), np.uint8)
    rgbe[..., :3] = np.clip(rgb * sc[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(m > 1e-32, np.clip(e + 128, 0, 255), 0).astype(np.uint8)
    with open(os.path.join(TEX, name), 'wb') as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {h} +X {w}\n".encode())
        f.write(rgbe.tobytes())


# ------------------------------------------------------------------ kits and shots
class Kit:
    """Geometry, materials, images, programs and nodes that live in one binary file (generated/NAME.bin)."""

    def __init__(self, name):
        self.name = name; self.blob = Blob(name + ".bin")
        self.geo = {}; self.mats = {}; self.imgs = {}; self.progs = {}; self.nodes = []

    def geom(self, name, m, normals=True, morphs=None):
        g = self.blob.mesh(self.name + "." + name, m)
        if not normals:
            del g["attributes"]["NORMAL"]
        if morphs:
            g["morphs"] = {k: {"POSITION": self.blob.add(f"{self.name}.{name}.m{k}", v, "vec3")} for k, v in morphs.items()}
        self.geo[name] = g
        return name

    def node(self, name, geometry, mat, tags=("set",), **kw):
        n = {"type": "mesh", "name": name, "geometry": geometry, "materials": [mat] if isinstance(mat, str) else mat}
        if tags:
            n["light_link_tags"] = list(tags)
        n.update(kw)
        return n

    def mesh(self, name, m, mat, tags=("set",), normals=True, parent=None, **kw):
        self.geom(name, m, normals)
        n = self.node(name, name, mat, tags, **kw)
        (self.nodes if parent is None else parent.setdefault("children", [])).append(n)
        return n

    def curves(self, name, P, widths, counts, mat, col=None, tags=("set",), **kw):
        pre = self.name + "." + name
        attrs = {"POSITION": self.blob.add(pre + ".P", np.asarray(P, np.float32), "vec3")}
        if col is not None:
            attrs["COLOR_0"] = self.blob.add(pre + ".C", np.asarray(col, np.float32), "vec3")
        self.geo[name] = {"topology": "curves", "attributes": attrs,
                          "widths": self.blob.add(pre + ".W", np.asarray(widths, np.float32), "f32"),
                          "curve_vertex_counts": self.blob.add(pre + ".K", np.asarray(counts, np.uint32), "u32")}
        n = {"type": "mesh", "name": name, "geometry": name, "materials": [mat], "light_link_tags": list(tags)}
        n.update(kw); self.nodes.append(n)
        return n

    def image(self, key, fname, data=True, wrap=True):
        d = {"file": "tex/" + fname}
        if data:
            d["color_space"] = "Non-Color"
        if wrap:
            d["wrap_s"] = "repeat"; d["wrap_t"] = "repeat"
        self.imgs[key] = d

    def write(self):
        self.blob.write(os.path.join(BUILD, self.name + ".bin"))
        return os.path.getsize(os.path.join(BUILD, self.name + ".bin")) / 1e6


def light(**kw):
    n = {"type": "light"}; n.update(kw)
    for k in ("translation", "target", "color"):
        if k in n and not isinstance(n[k], str):
            n[k] = [float(x) for x in n[k]]
    return n


def r6(v):
    return [round(float(x), 6) for x in v]


def track(path, keys, interp="LINEAR"):
    return {"path": path, "interpolation": interp, "keys": keys}


def write_shot(name, kits, nodes, tracks, cam, duration, res=(1920, 1080), look="punchy", exposure=0.0,
               mats=None, shutter=0.5):
    """cam: dict(pos, target, lens, fstop, focus) with constant values; animated cameras add tracks on
    nodes cam/camtarget and material lens."""
    d = {"version": 2, "render": {"resolution": list(res), "camera": "cam", "fps": FPS, "duration": float(duration)},
         "programs": {}, "buffers": {}, "geometry": {}, "images": {}, "materials": {}, "nodes": []}
    if shutter:
        d["render"]["motion_blur"] = {"shutter": shutter}
    for k in kits:
        d["programs"].update(k.progs); d["buffers"].update(k.blob.buffers); d["geometry"].update(k.geo)
        d["images"].update(k.imgs); d["materials"].update(json.loads(json.dumps(k.mats)))
    d["materials"].update(mats or {})
    pos = np.asarray(cam["pos"], float); tgt = np.asarray(cam["target"], float)
    focus = cam.get("focus") or float(np.linalg.norm(tgt - pos))
    d["materials"]["lens"] = {"program": "std/camera", "inputs": {"lens": cam.get("lens", 50), "use_dof": True,
                              "focus_distance": focus, "aperture_fstop": cam.get("fstop", 4.0), "sensor_width": 36,
                              "clip_start": 0.01, "aperture_blades": cam.get("blades", 0)}}
    d["nodes"] = list(nodes) + [{"type": "node", "name": "camtarget", "translation": r6(tgt)},
                                {"type": "camera", "name": "cam", "material": "lens", "target": "camtarget", "translation": r6(pos)}]
    d["composition"] = {"space": "3d", "view": {"program": "std/agx", "inputs": {"look": look, "exposure": exposure}}}
    if tracks:
        d["animation"] = [{"tracks": tracks}]
    with open(os.path.join(BUILD, name + ".json"), "w") as f:
        json.dump(d, f, separators=(",", ":"))
    return d
