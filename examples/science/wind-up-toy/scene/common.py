"""Shared kit for the toy character studies: a scene builder (one binary buffer + JSON per still), texture writers,
mesh curvature (for edge wear and crevice grime), the painted-tin surface program and a room haze carrier.

Units are metres; +Y up; characters face +Z. Every scene is generated/<name>.json + generated/<name>.bin + generated/tex/.
"""
import json, math, os
import numpy as np
from PIL import Image
from mesh import Mesh, Blob, merge, T, S, Rx, Ry, Rz, chain, box, recompute_normals
from noise import to_u8, lin2srgb, enc_normal

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.normpath(os.path.join(HERE, '..', 'generated'))
TEX = os.path.join(BUILD, 'tex')
os.makedirs(TEX, exist_ok=True)


# ---------------------------------------------------------------- textures
def save_rgb(name, lin):
    Image.fromarray(to_u8(lin2srgb(lin))).save(os.path.join(TEX, name + '.png'))
    return {"file": f"tex/{name}.png"}


def save_gray(name, x):
    Image.fromarray(to_u8(x)).save(os.path.join(TEX, name + '.png'))
    return {"file": f"tex/{name}.png", "color_space": "Non-Color"}


def save_normal(name, n):
    Image.fromarray(enc_normal(n)).save(os.path.join(TEX, name + '.png'))
    return {"file": f"tex/{name}.png", "color_space": "Non-Color"}


def save_hdr(name, rgb):
    rgb = np.asarray(rgb, np.float32)
    h, w, _ = rgb.shape
    m = rgb.max(-1)
    e = np.ceil(np.log2(np.maximum(m, 1e-32)))
    sc = np.where(m > 1e-32, 256.0 / np.exp2(e), 0)
    rgbe = np.zeros((h, w, 4), np.uint8)
    rgbe[..., :3] = np.clip(rgb * sc[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(m > 1e-32, np.clip(e + 128, 0, 255), 0).astype(np.uint8)
    with open(os.path.join(TEX, name + '.hdr'), 'wb') as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {h} +X {w}\n".encode())
        f.write(rgbe.tobytes())
    return {"file": f"tex/{name}.hdr"}


def room_env(name, top, horizon, ground, window=None, w=1024, h=512):
    """Simple interior environment: vertical gradient plus an optional soft bright window patch.
    window = (azimuth_rad, elevation_rad, half_width_rad, half_height_rad, rgb)."""
    u = (np.arange(w) + 0.5) / w; v = (np.arange(h) + 0.5) / h
    U, V = np.meshgrid(u, v)
    el = (0.5 - V) * math.pi
    az = (U - 0.5) * 2 * math.pi
    t = np.clip(np.sin(np.maximum(el, 0)), 0, 1) ** 0.6
    col = np.array(horizon)[None, None] * (1 - t[..., None]) + np.array(top)[None, None] * t[..., None]
    col = np.where((el < 0)[..., None], np.array(ground)[None, None] + 0 * col, col)
    if window is not None:
        a0, e0, hw, hh, c = window
        da = np.angle(np.exp(1j * (az - a0)))
        m = np.clip(1.4 - np.maximum(np.abs(da) / hw, np.abs(el - e0) / hh), 0, 1) ** 2
        col = col + m[..., None] * np.array(c)[None, None]
    return save_hdr(name, col.astype(np.float32))


def plain(name, rgb):
    """4x4 constant image (for painted parts without a print)."""
    return save_rgb(name, np.ones((4, 4, 3)) * np.asarray(rgb))


# ---------------------------------------------------------------- mesh helpers
def edges_of(m):
    f = m.idx.reshape(-1, 3)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.sort(e, 1)
    return np.unique(e, axis=0)


def weld_pos(m, eps=1e-6):
    """Index map that merges vertices at the same position (seams), for curvature across uv seams."""
    key = np.round(m.p / eps).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1)


def curvature(m, scale):
    """Signed mean-curvature-like value per vertex: + on convex edges, - in creases; scaled by `scale` (m)."""
    rep = weld_pos(m)
    nrep = rep.max() + 1
    P = np.zeros((nrep, 3)); N = np.zeros((nrep, 3)); cnt = np.zeros(nrep)
    np.add.at(P, rep, m.p); np.add.at(N, rep, m.n); np.add.at(cnt, rep, 1)
    P /= cnt[:, None]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    f = rep[m.idx.reshape(-1, 3)]
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    S_ = np.zeros((nrep, 3)); c = np.zeros(nrep)
    np.add.at(S_, e[:, 0], P[e[:, 1]]); np.add.at(S_, e[:, 1], P[e[:, 0]])
    np.add.at(c, e[:, 0], 1); np.add.at(c, e[:, 1], 1)
    L = S_ / np.maximum(c, 1)[:, None] - P
    el = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1)
    ml = np.zeros(nrep); np.add.at(ml, e[:, 0], el); np.add.at(ml, e[:, 1], el)
    ml = ml / np.maximum(c, 1)
    k = -np.sum(L * N, 1) / np.maximum(ml ** 2, 1e-12) * scale
    return k[rep].astype(np.float32)


def smooth_vals(m, v, iters=2):
    rep = weld_pos(m); nrep = rep.max() + 1
    vv = np.zeros(nrep); c = np.zeros(nrep); np.add.at(vv, rep, v); np.add.at(c, rep, 1); vv /= c
    f = rep[m.idx.reshape(-1, 3)]
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    for _ in range(iters):
        s = np.zeros(nrep); cc = np.zeros(nrep)
        np.add.at(s, e[:, 0], vv[e[:, 1]]); np.add.at(cc, e[:, 0], 1)
        np.add.at(s, e[:, 1], vv[e[:, 0]]); np.add.at(cc, e[:, 1], 1)
        vv = 0.5 * vv + 0.5 * s / np.maximum(cc, 1)
    return vv[rep].astype(np.float32)


def wear_grime(m, wear_scale, grime_scale, noise=None, smooth=1):
    """Per-vertex (wear, grime) in [0,1]: wear on convex edges, grime in concave creases."""
    k = curvature(m, 1.0)
    k = smooth_vals(m, k, smooth)
    wear = np.clip(k * wear_scale, 0, 1)
    grime = np.clip(-k * grime_scale, 0, 1)
    if noise is not None:
        wear = np.clip(wear * (0.6 + 0.8 * noise), 0, 1)
    return wear.astype(np.float32), grime.astype(np.float32)


def fix_winding(m):
    """Make each triangle's winding agree with its vertex normals (outward for every smooth primitive here)."""
    f = m.idx.reshape(-1, 3).copy(); p = m.p
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    vn = m.n[f[:, 0]] + m.n[f[:, 1]] + m.n[f[:, 2]]
    bad = np.sum(fn * vn, 1) < 0
    if bad.any():
        f[bad] = f[bad][:, ::-1]
        m = m.copy(); m.idx = f.reshape(-1)
    return m


def hemisphere_cap(r, h, segs=64, rings=16):
    """Spherical cap of base radius r and height h, base at y=0, pointing +Y (outward normals)."""
    R = (r * r + h * h) / (2 * h)
    a = math.asin(r / R)
    from mesh import revolve
    prof = [(R * math.sin(t), R * math.cos(t) - (R - h)) for t in np.linspace(a, 0, rings)]
    m = revolve(prof, segs=segs)
    return orient_out(m, center=(0, -r, 0))


def disc(r, segs=64, y=0.0):
    th = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    P = np.vstack([[0, y, 0], np.c_[r * np.cos(th), np.full(segs, y), -r * np.sin(th)]])
    uv = np.vstack([[0.5, 0.5], np.c_[0.5 + 0.5 * np.cos(th), 0.5 + 0.5 * np.sin(th)]])
    idx = np.array([[0, 1 + j, 1 + (j + 1) % segs] for j in range(segs)])
    m = Mesh(P, np.tile([0, 1, 0], (len(P), 1)), uv, idx.reshape(-1))
    f = m.idx.reshape(-1, 3)
    fn = np.cross(P[f[0, 1]] - P[f[0, 0]], P[f[0, 2]] - P[f[0, 0]])
    if fn[1] < 0:
        m.idx = f[:, ::-1].reshape(-1)
    return m


def orient_out(m, center=None):
    """Flip winding (and normals) so faces point away from `center` on average."""
    c = m.p.mean(0) if center is None else np.asarray(center)
    f = m.idx.reshape(-1, 3); p = m.p
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    if np.mean(np.sum(fn * (p[f[:, 0]] - c), 1)) < 0:
        m.idx = f[:, ::-1].reshape(-1).copy()
    m = recompute_normals(m)
    return m


# ---------------------------------------------------------------- programs
PAINT_SLANG = r"""
// Painted or printed tin over bare metal: albedo image times tint for the paint; a per-vertex wear attribute (convex
// edges) broken up by a detail image reveals bright metal; a grime attribute darkens creases. Clear lacquer on top.
import vork;
import std.texture;
struct Inputs {
    Image albedo;
    Image detail;              // grey noise, tiles in object metres via TEXCOORD_0 * detail_scale
    Attribute<float> wear;
    Attribute<float> grime;
    float3 tint = float3(1.0);
    float3 metal = float3(0.82, 0.8, 0.76);
    float paint_rough = 0.3;
    float metal_rough = 0.28;
    float coat = 0.5;
    float wear_amount = 1.0;
    float grime_amount = 0.6;
    float detail_scale = 1.0;
    float paint_metal = 0.0;   // metallic paint flake (0 = plain enamel)
};
Closure surface(ShadingContext ctx, Inputs i) {
    let uv = ctx.TEXCOORD_0;
    let fp = texture_footprint(uv, ctx.duv_dx[0], ctx.duv_dy[0], ctx);
    let a = texture_sample(i.albedo, fp, ctx).rgb;
    let duv = uv * i.detail_scale;
    let fd = texture_footprint(duv, ctx.duv_dx[0] * i.detail_scale, ctx.duv_dy[0] * i.detail_scale, ctx);
    let d = texture_sample(i.detail, fd, ctx).r;
    let w = read_attribute(i.wear, ctx).value;
    let g = read_attribute(i.grime, ctx).value;
    float m = smoothstep(0.55, 0.62, w * i.wear_amount * (0.55 + 0.9 * d));
    float gr = clamp(g * i.grime_amount * (0.6 + 0.8 * d), 0.0, 0.85);
    Closure c = {};
    float3 paint = a * i.tint * (1.0 - gr);
    float3 metal = i.metal * (1.0 - 0.6 * gr);
    c.base_color = saturate(lerp(paint, metal, m));
    c.base_metalness = lerp(i.paint_metal, 1.0, m);
    c.specular_roughness = clamp(lerp(i.paint_rough * (0.85 + 0.3 * d), i.metal_rough, m) + 0.25 * gr, 0.03, 1.0);
    c.coat_weight = i.coat * (1.0 - m) * (1.0 - gr);
    c.coat_roughness = 0.08 + 0.1 * d;
    return c;
}
"""

HAZE_SLANG = r"""
// Room haze in a closed box carrier: a little uniform dust so lamp beams and window light read, slowly varying.
import vork;
struct Inputs {
    float3 scattering = float3(0.25, 0.25, 0.25);  // per metre
    float anisotropy = 0.55;
    float variation = 0.35;
    float freq = 6.0;
};
MediumCoefficients medium(MediumContext ctx, Inputs i) {
    float3 p = clamp(ctx.position, float3(-5.0), float3(5.0));
    float f = clamp(i.freq, 0.0, 40.0);
    float a = clamp(sin(p.x * f * 0.37 + p.y * f * 0.21), -1.0, 1.0) * clamp(cos(p.z * f * 0.29 - p.x * f * 0.13), -1.0, 1.0);
    float n = clamp(1.0 + clamp(i.variation, 0.0, 1.0) * a, 0.0, 2.0);
    MediumCoefficients m;
    m.scattering = clamp(i.scattering, float3(0.0), float3(100.0)) * n;
    m.absorption = float3(0.0);
    m.anisotropy = clamp(i.anisotropy, -0.9, 0.9);
    return m;
}
"""


# ---------------------------------------------------------------- scene builder
def quat_from_matrix(m):
    r = np.asarray(m, np.float64)[:3, :3]
    r = r / np.linalg.norm(r, axis=0)
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2; w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s; y = (r[0, 2] - r[2, 0]) / s; z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2; w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s; y = (r[0, 1] + r[1, 0]) / s; z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2; w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s; y = 0.25 * s; z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2; w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s; y = (r[1, 2] + r[2, 1]) / s; z = 0.25 * s
    return [float(x), float(y), float(z), float(w)]


class Scene:
    def __init__(self, name):
        self.name = name
        self.blob = Blob(name + ".bin")
        self.geo = {}; self.mats = {}; self.imgs = {}; self.nodes = []; self.programs = {}
        self.render = {"resolution": [1920, 1080], "fps": 24, "camera": "cam", "duration": 1.0}
        self.animation = []

    # programs
    def paint_program(self):
        if "paint" not in self.programs:
            with open(os.path.join(BUILD, "paint.slang"), "w") as f:
                f.write(PAINT_SLANG)
            self.programs["paint"] = {"file": "paint.slang"}
            if "detail" not in self.imgs:
                from noise import spectral
                d = spectral(512, 1.4, seed=5, fmin=2) * 0.22 + spectral(512, 0.8, seed=6, fmin=40) * 0.12 + 0.5
                self.imgs["detail"] = dict(save_gray("detail", np.clip(d, 0, 1)), wrap_s="repeat", wrap_t="repeat")

    def haze(self, size, center, scattering=0.25, anisotropy=0.55, variation=0.35, freq=6.0):
        with open(os.path.join(BUILD, "haze.slang"), "w") as f:
            f.write(HAZE_SLANG)
        self.programs["haze"] = {"file": "haze.slang"}
        sc = scattering if hasattr(scattering, '__len__') else [scattering] * 3
        self.mats["haze"] = {"program": "haze", "inputs": {"scattering": list(map(float, sc)), "anisotropy": anisotropy,
                                                           "variation": variation, "freq": freq}}
        b = box(size)
        self.mesh("haze", b, "haze", translation=list(map(float, center)))

    def image(self, name, spec, repeat=False):
        s = dict(spec)
        if repeat:
            s.update(wrap_s="repeat", wrap_t="repeat")
        self.imgs[name] = s
        return name

    def mat(self, name, inputs, program=None):
        d = {"inputs": inputs}
        if program:
            d["program"] = program
        self.mats[name] = d
        return name

    def paint_mat(self, name, albedo_img, tint=(1, 1, 1), metal=(0.82, 0.8, 0.76), paint_rough=0.3, metal_rough=0.28,
                  coat=0.5, wear_amount=1.0, grime_amount=0.6, detail_scale=8.0, paint_metal=0.0):
        self.paint_program()
        self.mats[name] = {"program": "paint", "inputs": {
            "albedo": {"image": albedo_img}, "detail": {"image": "detail"},
            "wear": {"attribute": "WEAR"}, "grime": {"attribute": "GRIME"},
            "tint": list(map(float, tint)), "metal": list(map(float, metal)), "paint_rough": paint_rough,
            "metal_rough": metal_rough, "coat": coat, "wear_amount": wear_amount, "grime_amount": grime_amount,
            "detail_scale": detail_scale, "paint_metal": paint_metal}}
        return name

    def mesh(self, name, m, mat, wear=None, **kw):
        """wear: None, or (wear_scale, grime_scale) to compute WEAR/GRIME attributes, or explicit arrays."""
        m = fix_winding(m)
        extra = {}
        if wear is not None:
            if isinstance(wear, tuple) and len(wear) == 2 and np.isscalar(wear[0]):
                w, g = wear_grime(m, wear[0], wear[1])
            else:
                w, g = wear
            extra = {"WEAR": (w, "f32"), "GRIME": (g, "f32")}
        self.geo[name] = self.blob.mesh(name, m, extra)
        self.meshdata = getattr(self, "meshdata", {}); self.meshdata[name] = m
        n = {"type": "mesh", "name": name, "geometry": name, "materials": [mat]}
        n.update(kw)
        self.nodes.append(n)
        return n

    def curves(self, name, P, widths, counts, mat, col=None, **kw):
        attrs = {"POSITION": self.blob.add(name + ".P", np.asarray(P, np.float32), "vec3")}
        if col is not None:
            attrs["COLOR_0"] = self.blob.add(name + ".C", np.asarray(col, np.float32), "vec3")
        self.geo[name] = {"topology": "curves", "attributes": attrs,
                          "widths": self.blob.add(name + ".W", np.asarray(widths, np.float32), "f32"),
                          "curve_vertex_counts": self.blob.add(name + ".K", np.asarray(counts, np.uint32), "u32")}
        n = {"type": "mesh", "name": name, "geometry": name, "materials": [mat]}
        n.update(kw); self.nodes.append(n)
        return n

    def light(self, name, shape, **kw):
        n = {"type": "light", "name": name, "shape": shape}
        for k, v in kw.items():
            n[k] = [float(x) for x in v] if isinstance(v, (list, tuple, np.ndarray)) and not (len(v) and isinstance(v[0], str)) else v
        self.nodes.append(n)
        self.nodes_by = getattr(self, "nodes_by", {}); self.nodes_by[name] = n
        return n

    def env(self, img_name, energy=1.0):
        self.mats["env"] = {"program": "std/environment_image", "inputs": {"image": {"image": img_name}}}
        self.light("env", "environment", material="env", energy=energy)

    def camera(self, pos, target, lens=50, fstop=2.8, focus=None, clip_start=0.01, sensor=36):
        pos = np.asarray(pos, float); target = np.asarray(target, float)
        fd = float(np.linalg.norm(target - pos)) if focus is None else float(focus)
        self.mats["lens"] = {"program": "std/camera", "inputs": {"lens": lens, "use_dof": fstop > 0, "focus_distance": fd,
                                                                 "aperture_fstop": max(fstop, 0.1), "sensor_width": sensor,
                                                                 "clip_start": clip_start}}
        self.nodes.append({"type": "node", "name": "camtarget", "translation": [float(x) for x in target]})
        self.nodes.append({"type": "camera", "name": "cam", "material": "lens", "target": "camtarget",
                           "translation": [float(x) for x in pos]})

    def write(self):
        self.blob.write(os.path.join(BUILD, self.name + ".bin"))
        scene = {"version": 2, "render": self.render, "programs": self.programs, "buffers": self.blob.buffers,
                 "geometry": self.geo, "images": self.imgs, "materials": self.mats, "nodes": self.nodes}
        if self.animation:
            scene["animation"] = self.animation
        if getattr(self, "composition", None):
            scene["composition"] = self.composition
        with open(os.path.join(BUILD, self.name + ".json"), "w") as f:
            json.dump(scene, f, separators=(",", ":"))
        nb = os.path.getsize(os.path.join(BUILD, self.name + ".bin"))
        print(f"{self.name}: {len(self.nodes)} nodes, {nb / 1e6:.1f} MB")


def place(m, M):
    """Apply a 4x4 to a mesh (alias)."""
    return m.xf(M)


def variant(src, name, pos, target, lens=50, fstop=2.8, focus=None, res=None):
    """A second camera on an already written scene: same buffers, new JSON."""
    with open(os.path.join(BUILD, src + ".json")) as f:
        d = json.load(f)
    pos = np.asarray(pos, float); target = np.asarray(target, float)
    fd = float(np.linalg.norm(target - pos)) if focus is None else float(focus)
    d["materials"]["lens"]["inputs"].update({"lens": lens, "focus_distance": fd, "aperture_fstop": fstop})
    for n in d["nodes"]:
        if n["name"] == "camtarget":
            n["translation"] = [float(x) for x in target]
        if n["name"] == "cam":
            n["translation"] = [float(x) for x in pos]
    if res:
        d["render"]["resolution"] = list(res)
    with open(os.path.join(BUILD, name + ".json"), "w") as f:
        json.dump(d, f, separators=(",", ":"))


# ---------------------------------------------------------------- animation kit (rigid parts, baked LINEAR tracks)
def about(p, R):
    """Rotation R (4x4) about the point p."""
    return T(*p) @ R @ T(*(-np.asarray(p, float)))


def rot_axis(axis, a):
    """4x4 rotation by angle a about a unit axis through the origin (Rodrigues)."""
    k = np.asarray(axis, float); k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    m = np.eye(4); m[:3, :3] = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
    return m


def align_y(origin, ydir, hint=(0, 0, 1)):
    """Frame at origin whose +Y points along ydir; +Z toward hint (projected)."""
    y = np.asarray(ydir, float); n = np.linalg.norm(y); y = y / n
    z = np.asarray(hint, float) - y * np.dot(hint, y)
    if np.linalg.norm(z) < 1e-9:
        z = np.array([1.0, 0, 0]) - y * y[0]
    z /= np.linalg.norm(z); x = np.cross(y, z)
    m = np.eye(4); m[:3, 0] = x; m[:3, 1] = y; m[:3, 2] = z; m[:3, 3] = origin
    return m


def ease(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def keyed(t, keys, fn=ease):
    """Piecewise eased interpolation through [(time, value), ...]; value scalar or array."""
    ts = [k[0] for k in keys]
    if t <= ts[0]:
        return np.asarray(keys[0][1], float)
    for (t0, v0), (t1, v1) in zip(keys[:-1], keys[1:]):
        if t <= t1:
            u = fn((t - t0) / max(t1 - t0, 1e-9))
            return np.asarray(v0, float) * (1 - u) + np.asarray(v1, float) * u
    return np.asarray(keys[-1][1], float)


def spring(drive, dt, freq=6.0, damp=0.25):
    """Damped spring response x'' = w^2 (drive - x) - 2 z w x' over a sampled drive signal (follow-through)."""
    w = 2 * math.pi * freq
    x = np.zeros_like(np.asarray(drive, float)); v = np.zeros_like(x[0]) if x.ndim > 1 else 0.0
    x[0] = drive[0]
    for i in range(1, len(drive)):
        a = w * w * (drive[i] - x[i - 1]) - 2 * damp * w * v
        v = v + a * dt
        x[i] = x[i - 1] + v * dt
    return x


class Anim:
    """Collects a world matrix per sample for animated nodes and scalar tracks, and writes the animation layer."""

    def __init__(self, duration, rate=96):
        self.times = np.arange(int(round(duration * rate)) + 1) / rate
        self.dt = 1.0 / rate
        self.mats = {}; self.scalars = {}

    def node(self, name, mats, parts=("translation", "rotation", "scale")):
        self.mats[name] = mats
        self.parts = getattr(self, "parts", {}); self.parts[name] = parts

    def scalar(self, path, values):
        self.scalars[tuple(path)] = values

    def layer(self):
        tracks = []
        for name, mats in self.mats.items():
            Tk, Rk, Sk = [], [], []
            prev = None
            for t, m in zip(self.times, mats):
                m = np.asarray(m, float)
                s = np.linalg.norm(m[:3, :3], axis=0)
                q = np.array(quat_from_matrix(m[:3, :3] / s))
                if prev is not None and np.dot(prev, q) < 0:
                    q = -q
                prev = q
                tt = round(float(t), 6)
                Tk.append([tt, [round(float(x), 7) for x in m[:3, 3]]])
                Rk.append([tt, [round(float(x), 7) for x in q]])
                Sk.append([tt, [round(float(x), 6) for x in s]])
            for path, keys in (("translation", Tk), ("rotation", Rk), ("scale", Sk)):
                if path not in self.parts.get(name, (path,)):
                    continue
                v = np.array([k[1] for k in keys])
                if np.ptp(v, axis=0).max() < 1e-7:
                    keys = [keys[0], keys[-1]]
                tracks.append({"path": ["nodes", name, path], "interpolation": "LINEAR", "keys": keys})
        for path, vals in self.scalars.items():
            keys = [[round(float(t), 6), round(float(v), 6)] for t, v in zip(self.times, vals)]
            tracks.append({"path": list(path), "interpolation": "LINEAR", "keys": keys})
        return {"tracks": tracks}
