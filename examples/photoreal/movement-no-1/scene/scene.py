"""Write the vork scene: parts as nodes (mm -> m), studio sweep, lights, camera, materials, animation tracks."""
import json, math, os
import numpy as np
from mesh import Mesh, Blob, T, S
from geo import mergeT, xfT, lathe, extrude, rrect
from shapely.geometry import box as sbox

MM = 0.001
HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(os.path.dirname(HERE), 'generated')

MATERIALS = {
    'brass': {"inputs": {"base_color": [0.93, 0.74, 0.43], "base_metalness": 1.0, "specular_roughness": 0.17}},
    'brass_cyl': {"inputs": {"base_color": [0.95, 0.77, 0.46], "base_metalness": 1.0, "specular_roughness": 0.16,
                             "specular_roughness_anisotropy": 0.6}},
    'brass_turned': {"inputs": {"base_color": [0.95, 0.77, 0.46], "base_metalness": 1.0,
                                "specular_roughness": {"image": "turned"}, "specular_roughness_anisotropy": 0.6}},
    'steel': {"inputs": {"base_color": [0.80, 0.81, 0.83], "base_metalness": 1.0, "specular_roughness": 0.1}},
    'comb': {"inputs": {"base_color": [0.80, 0.81, 0.83], "base_metalness": 1.0, "specular_roughness": 0.24,
                        "specular_roughness_anisotropy": 0.75}},
    'blued': {"inputs": {"base_color": [0.05, 0.10, 0.42], "base_metalness": 1.0, "specular_roughness": 0.12}},
    'plate': {"inputs": {"base_color": [0.76, 0.78, 0.82], "base_metalness": 1.0, "specular_roughness": 0.24,
                         "geometry_normal": {"image": "perlage"}}},
    'plate_plain': {"inputs": {"base_color": [0.76, 0.78, 0.82], "base_metalness": 1.0, "specular_roughness": 0.22}},
    'plate_cotes': {"inputs": {"base_color": [0.76, 0.78, 0.82], "base_metalness": 1.0, "specular_roughness": 0.12,
                               "geometry_normal": {"image": "cotes"}}},
    'glass': {"inputs": {"base_color": [1, 1, 1], "transmission_weight": 1.0, "specular_ior": 1.52,
                         "specular_roughness": 0.0, "transmission_color": [0.94, 0.98, 0.97]}},
    'lead': {"inputs": {"base_color": [0.42, 0.43, 0.45], "base_metalness": 1.0, "specular_roughness": 0.45}},
    'vane': {"inputs": {"base_color": [0.93, 0.74, 0.43], "base_metalness": 1.0, "specular_roughness": 0.28}},
    'slotdark': {"inputs": {"base_color": [0.02, 0.02, 0.025], "specular_roughness": 0.5}},
    'sweep': {"inputs": {"base_color": [0.05, 0.056, 0.066], "specular_roughness": 0.45, "specular_weight": 0.5}},
    'ruby': {"inputs": {"base_color": [1, 1, 1], "transmission_weight": 1.0, "specular_ior": 1.76, "specular_roughness": 0.02,
                        "transmission_color": [0.85, 0.06, 0.12], "transmission_depth": 0.0}},
}


def quat_x(a):
    return [math.sin(a / 2), 0.0, 0.0, math.cos(a / 2)]


def quat_mul(q, r):
    x1, y1, z1, w1 = q; x2, y2, z2, w2 = r
    return [w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2]


def sweep_mesh(floor_y, back_z, radius, width, depth, height):
    """Seamless studio sweep: floor from z=+depth to the curve, quarter-round of `radius`, wall up to height."""
    pts = []
    for z in np.linspace(depth, back_z + radius, 24):
        pts.append((z, floor_y))
    for a in np.linspace(0, math.pi / 2, 40)[1:]:
        pts.append((back_z + radius - radius * math.sin(a), floor_y + radius - radius * math.cos(a)))
    for y in np.linspace(floor_y + radius, height, 16)[1:]:
        pts.append((back_z, y))
    pts = np.array(pts)
    xs = np.linspace(-width / 2, width / 2, 33)
    P = []; N = []; UV = []
    for i, (z, y) in enumerate(pts):
        if i == 0:
            d = pts[1] - pts[0]
        elif i == len(pts) - 1:
            d = pts[-1] - pts[-2]
        else:
            d = pts[i + 1] - pts[i - 1]
        d = d / np.linalg.norm(d)
        n = (d[1], -d[0])           # (nz, ny) rotate: walking -z then +y, inward normal faces +z/+y
        n = (-n[0], -n[1]) if (-n[0]) * 0 + (-n[1]) < 0 and i < 5 else n
        for x in xs:
            P.append((x, y, z)); UV.append((x, i)); N.append((0, 0, 0))
    P = np.array(P); rows, cols = len(pts), len(xs)
    idx = []
    g = np.arange(rows * cols).reshape(rows, cols)
    a = g[:-1, :-1]; b = g[:-1, 1:]; c = g[1:, 1:]; d = g[1:, :-1]
    idx = np.stack([a, b, c, a, c, d], -1).reshape(-1)
    m = Mesh(P, np.zeros_like(P), np.array(UV), idx)
    from mesh import recompute_normals
    m = recompute_normals(m)
    # normals must face the camera side (+y on the floor)
    if m.n[0, 1] < 0:
        m.idx = m.idx.reshape(-1, 3)[:, ::-1].reshape(-1).copy(); m = recompute_normals(m)
    return m


class SceneWriter:
    def __init__(self, name):
        self.name = name
        self.blob = Blob(name + '.bin')
        self.geom = {}; self.nodes = []; self.tracks = []
        self.mats = dict(MATERIALS)
        self.images = {}

    def geometry(self, gname, m, scale=MM):
        nt = getattr(m, 'notan', False)
        m = xfT(m, S(scale)); m.notan = nt
        g = self.blob.mesh(gname, m)
        t = getattr(m, 'tan', None)
        if t is not None and not getattr(m, 'notan', False):
            t4 = np.c_[t, np.ones(len(t))].astype(np.float32)
            g["attributes"]["TANGENT"] = self.blob.add(gname + ".T", t4, "vec4")
        self.geom[gname] = g
        return gname

    def part_nodes(self, parts, matmap=None):
        """One node per part at its pivot; one mesh child per material. Children parts (comb teeth) nest."""
        matmap = matmap or {}

        def mk(p):
            kids = []
            for mat, m in p.merged().items():
                gname = 'g_%s_%s' % (p.name, mat)
                self.geometry(gname, m)
                kids.append({"type": "mesh", "name": "m_%s_%s" % (p.name, mat), "geometry": gname,
                             "materials": [matmap.get((p.name, mat), mat)]})
            for c in p.children:
                cn = mk(c)
                cn["translation"] = [float(v) * MM for v in (c.pivot - p.pivot)]
                kids.append(cn)
            return {"type": "node", "name": p.name, "translation": [float(v) * MM for v in p.pivot], "children": kids}

        def tag(n):
            n["light_link_tags"] = ["obj"]
            return n

        for p in parts.values():
            self.nodes.append(tag(mk(p)))

    def track(self, node, prop, keys, interp="LINEAR"):
        self.tracks.append({"path": ["nodes", node, prop], "interpolation": interp, "keys": keys})

    def write(self, render, extra_nodes=(), animation_extra=()):
        os.makedirs(BUILD, exist_ok=True)
        self.blob.write(os.path.join(BUILD, self.name + '.bin'))
        images = {"perlage": {"file": "tex/perlage.png", "color_space": "Non-Color"},
                  "cotes": {"file": "tex/cotes.png", "color_space": "Non-Color"},
                  "turned": {"file": "tex/turned.png", "color_space": "Non-Color"}}
        images.update(self.images)
        scene = {"version": 2, "render": render, "buffers": self.blob.buffers, "geometry": self.geom,
                 "images": images,
                 "materials": self.mats, "nodes": list(self.nodes) + list(extra_nodes)}
        anim = []
        if self.tracks:
            anim.append({"tracks": self.tracks})
        anim += list(animation_extra)
        if anim:
            scene["animation"] = anim
        path = os.path.join(BUILD, self.name + '.json')
        with open(path, 'w') as f:
            json.dump(scene, f, separators=(',', ':'))
        return path


def studio(sw, cam_pos, cam_target, lens=85, fstop=8.0, focus=None, floor_y=-0.062, key=1.0, bg=1.0):
    """Sweep, lights and camera (metres)."""
    sweep = sweep_mesh(floor_y, -0.55, 0.30, 3.0, 1.2, 1.2)
    sw.geometry('g_sweep', sweep, scale=1.0)
    focus = focus if focus is not None else float(np.linalg.norm(np.subtract(cam_pos, cam_target)))
    sw.mats['lens'] = {"program": "std/camera", "inputs": {"lens": lens, "use_dof": True, "aperture_fstop": fstop,
                                                           "focus_distance": focus, "clip_start": 0.01, "aperture_blades": 7}}
    O = ["obj"]
    nodes = [
        {"type": "mesh", "name": "sweep", "geometry": "g_sweep", "materials": ["sweep"], "light_link_tags": ["bg"]},
        {"type": "node", "name": "camtarget", "translation": list(cam_target)},
        {"type": "camera", "name": "cam", "material": "lens", "target": "camtarget", "translation": list(cam_pos)},
        # key: big soft box above, a little left and in front
        {"type": "light", "name": "key", "shape": "rectangle", "size": 0.42, "size_y": 0.30, "energy": 26.0 * key,
         "temperature": 5600, "color": [1, 1, 1], "translation": [-0.20, 0.42, 0.20], "target": [0.0, 0.0, 0.0],
         "illuminates": O},
        # two strip boxes behind for rims on the brass and the comb
        {"type": "light", "name": "rim_l", "shape": "rectangle", "size": 0.05, "size_y": 0.55, "energy": 9.0,
         "temperature": 6500, "color": [1, 1, 1], "translation": [-0.30, 0.10, -0.22], "target": [0.0, 0.01, 0.0],
         "illuminates": O},
        {"type": "light", "name": "rim_r", "shape": "rectangle", "size": 0.05, "size_y": 0.55, "energy": 9.0,
         "temperature": 4300, "color": [1, 1, 1], "translation": [0.32, 0.08, -0.20], "target": [0.0, 0.01, 0.0],
         "illuminates": O},
        # low warm card from the front right
        {"type": "light", "name": "fill", "shape": "rectangle", "size": 0.5, "size_y": 0.25, "energy": 1.2,
         "temperature": 4500, "color": [1, 1, 1], "translation": [0.32, 0.02, 0.38], "target": [0.0, 0.01, 0.0],
         "illuminates": O},
        # the backdrop has its own soft light: a pool on the floor under the movement fading up the wall
        {"type": "light", "name": "bg", "shape": "ellipse", "size": 0.9, "energy": 5.0 * bg,
         "temperature": 7000, "color": [1, 1, 1], "translation": [0.0, 0.75, -0.05], "target": [0.0, floor_y, -0.25],
         "illuminates": ["bg"], "visible_glossy": False},
        {"type": "light", "name": "env", "shape": "environment", "color": [0.55, 0.58, 0.62], "energy": 0.004},
    ]
    return nodes


# ---------------------------------------------------------------- the study and its lights
# Light groups and their levels; build_shot animates every energy as level(t) x full.
ROOM_LIGHTS = {   # name: full energy
    'lamp': 5.0, 'lamp_fill': 0.4, 'window': 9.0, 'env': 0.035,
}
STUDIO_LIGHTS = {'key': 26.0, 'rim_l': 9.0, 'rim_r': 9.0, 'fill': 1.2, 'bg': 0.7}


def room(sw, cam_pos, cam_target, lens=70, fstop=8.0, focus=None, room_level=1.0, studio_level=0.0, sparkle=0.25):
    """The study (desk, wall, props) with its lamp and window, plus the studio set linked to the
    movement only. room_level / studio_level scale the two groups (0..1); sparkle keeps a little of the studio rims
    on the metal while the room is lit."""
    import desk
    sw.mats.update(desk.MATERIALS); sw.images.update(desk.IMAGES)
    nodes = []
    for (obj, mat), ms in desk.build().items():
        g = sw.geometry('g_%s_%s' % (obj, mat), merge_t(ms), scale=1.0)
        tags = ["room", "wall"] if obj == 'wall' else ["room"]
        nodes.append({"type": "mesh", "name": "%s_%s" % (obj, mat), "geometry": g, "materials": [mat],
                      "light_link_tags": tags})
    focus = focus if focus is not None else float(np.linalg.norm(np.subtract(cam_pos, cam_target)))
    sw.mats['lens'] = {"program": "std/camera", "inputs": {"lens": lens, "use_dof": True, "aperture_fstop": fstop,
                                                           "focus_distance": focus, "clip_start": 0.005,
                                                           "aperture_blades": 7}}
    O = ["obj"]
    R, Sl = room_level, studio_level
    st = max(Sl, sparkle * R)
    nodes += [
        {"type": "node", "name": "camtarget", "translation": list(cam_target)},
        {"type": "camera", "name": "cam", "material": "lens", "target": "camtarget", "translation": list(cam_pos)},
        # the desk lamp, out of frame up and to the left: a warm pool on the desk around the movement
        {"type": "node", "name": "lamp_aim", "translation": [0.01, desk.DESK_Y, -0.02]},
        {"type": "light", "name": "lamp", "shape": "spot", "radius": 0.022, "spot_size": 0.62, "spot_blend": 0.8,
         "energy": ROOM_LIGHTS['lamp'] * R, "temperature": 2850, "color": [1, 1, 1],
         "translation": [-0.26, 0.40, 0.10], "target": "lamp_aim"},
        # the lamp's spill off the shade and ceiling: very soft and dim, same colour
        {"type": "light", "name": "lamp_fill", "shape": "rectangle", "size": 0.8, "size_y": 0.8,
         "energy": ROOM_LIGHTS['lamp_fill'] * R, "temperature": 3000, "color": [1, 1, 1],
         "translation": [-0.3, 0.9, 0.3], "target": [0.0, 0.0, -0.2]},
        # the window, out of frame to the right: cool daylight falling off across the wall and desk
        {"type": "light", "name": "window", "shape": "rectangle", "size": 0.75, "size_y": 0.9,
         "energy": ROOM_LIGHTS['window'] * R, "temperature": 6800, "color": [1, 1, 1],
         "translation": [1.05, 0.45, -0.22], "target": [0.0, 0.10, -0.32]},
        {"type": "light", "name": "env", "shape": "environment", "color": [0.62, 0.58, 0.52],
         "energy": ROOM_LIGHTS['env'] * R + 0.002},
        # the studio, linked to the movement only
        {"type": "light", "name": "key", "shape": "rectangle", "size": 0.42, "size_y": 0.30,
         "energy": STUDIO_LIGHTS['key'] * Sl, "temperature": 5600, "color": [1, 1, 1],
         "translation": [-0.20, 0.42, 0.20], "target": [0.0, 0.0, 0.0], "illuminates": O},
        {"type": "light", "name": "rim_l", "shape": "rectangle", "size": 0.05, "size_y": 0.55,
         "energy": STUDIO_LIGHTS['rim_l'] * st, "temperature": 6500, "color": [1, 1, 1],
         "translation": [-0.30, 0.10, -0.22], "target": [0.0, 0.01, 0.0], "illuminates": O},
        {"type": "light", "name": "rim_r", "shape": "rectangle", "size": 0.05, "size_y": 0.55,
         "energy": STUDIO_LIGHTS['rim_r'] * st, "temperature": 4300, "color": [1, 1, 1],
         "translation": [0.32, 0.08, -0.20], "target": [0.0, 0.01, 0.0], "illuminates": O},
        {"type": "light", "name": "fill", "shape": "rectangle", "size": 0.5, "size_y": 0.25,
         "energy": STUDIO_LIGHTS['fill'] * Sl, "temperature": 4500, "color": [1, 1, 1],
         "translation": [0.32, 0.02, 0.38], "target": [0.0, 0.01, 0.0], "illuminates": O},
        # the studio backdrop: a soft pool on the wall behind the hanging parts
        {"type": "light", "name": "bg", "shape": "ellipse", "size": 0.7, "energy": STUDIO_LIGHTS['bg'] * Sl,
         "temperature": 6500, "color": [1, 1, 1], "translation": [0.05, 0.55, -0.05],
         "target": [0.05, 0.12, desk.WALL_Z], "illuminates": ["wall"], "visible_glossy": False},
    ]
    return nodes


def merge_t(ms):
    """Merge meshes, keeping authored tangents when every piece has them (else vork derives them from UVs)."""
    from mesh import merge
    out = merge(ms)
    if all(getattr(m, 'tan', None) is not None for m in ms):
        out.tan = np.concatenate([m.tan for m in ms])
    else:
        out.notan = True
    return out
