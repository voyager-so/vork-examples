"""Lamplighter: shot definitions -> per-shot scene JSON in generated/.

  python scene/film.py            # every shot: generated/shot_*.json, set.bin, parts.bin, tex/, audit.txt
  python scene/film.py s5 s9      # only these shots (the set and characters are still rebuilt)
"""
import json, math, os, shutil, sys
import numpy as np
import scene as SC
import setpiece as SP
import robot as RB
import anim as A
from anim import C, Curve, const, Spring
from mesh import T, S, Rx, Ry, Rz

BUILD = SC.BUILD
FPS = 24
SUB = 4               # animation samples per frame (for motion blur of fast parts)


# ------------------------------------------------------------------ shared scene pieces
def base_scene(res=(1920, 1080)):
    geo, mats, imgs, nodes, info, bufs = SC.build_set()
    cgeo, parts, cimgs, cbufs = SC.build_characters()
    for table, a, b in (("geometry", geo, cgeo), ("images", imgs, cimgs), ("materials", mats, SC.ROBOT_MATS)):
        shared = sorted(a.keys() & b.keys())
        if shared:
            raise SystemExit(f"film.py: the set and the characters both define {table} {shared}; rename one of each")
    geo.update(cgeo); imgs.update(cimgs); bufs.update(cbufs)
    mats.update(SC.ROBOT_MATS)
    mats["skyenv"] = {"program": "std/environment_image", "inputs": {"image": {"image": "sky"}}}
    mats["air"] = {"program": "fog", "inputs": {}}
    sc = {"version": 2,
          "render": {"resolution": list(res), "fps": FPS, "camera": "cam", "motion_blur": {"shutter": 0.5}},
          "programs": {"fog": {"file": "fog.slang"}, "surf": {"file": "surf.slang"}},
          "buffers": bufs, "geometry": geo, "images": imgs, "materials": mats, "nodes": nodes, "animation": []}
    return sc, info, parts


def fog_carrier(sc):
    zc = (SP.Z_NEAR + 2 + SP.Z_FAR - 6) / 2; L = (SP.Z_NEAR + 2) - (SP.Z_FAR - 6)
    sc["geometry"]["aircarrier"] = {"std": "box", "size": [2 * SP.WALL_X - 0.02, 12.0, L]}
    sc["nodes"].append({"type": "mesh", "name": "air", "geometry": "aircarrier", "materials": ["air"],
                        "translation": [0, 6.0 - 0.005, zc]})


def lights(sc, lamp_on, eye_energy, lit_shot=False):
    L = sc["nodes"]
    L.append({"type": "light", "name": "sky", "shape": "environment", "material": "skyenv", "energy": 0.9})
    # cold backlight from the street beyond the far end of the alley
    L.append({"type": "light", "name": "far", "shape": "rectangle", "size": 3.2, "size_y": 5.0, "energy": 600.0,
              "color": [0.45, 0.6, 1.0], "translation": [0, 2.6, SP.Z_FAR - 1.0], "target": [0, 1.2, 0],
              "visible_camera": False})
    # dusk sky key from above, cool and soft (moon/sky over the rooftops)
    L.append({"type": "light", "name": "moon", "shape": "sun", "angle": 0.15, "energy": 0.9, "color": [0.55, 0.68, 1.0],
              "rotation": list(A.quat(Ry(0.5) @ Rx(-1.15))), "visible_camera": False})
    # the open strip of dusk sky over the alley: a broad, soft, cool top light
    L.append({"type": "light", "name": "skyslot", "shape": "rectangle", "size": 2.6, "size_y": 22.0, "energy": 500.0,
              "color": [0.5, 0.62, 1.0], "translation": [0, 7.3, -7.0], "rotation": list(A.quat(Rx(-math.pi / 2))),
              "visible_camera": False})
    # a cool street lamp glowing in the fog on the cross street beyond the alley
    L.append({"type": "light", "name": "farlamp", "shape": "point", "radius": 0.05, "energy": 160.0, "color": [0.75, 0.82, 1.0],
              "translation": [1.2, 3.6, SP.Z_FAR - 3.0], "visible_camera": False})
    lp = SC_INFO["lamp"]["mantle_pos"]
    L.append({"type": "light", "name": "lampl", "shape": "point", "radius": 0.025, "energy": 0.0,
              "color": [1.0, 0.66, 0.32], "translation": [float(x) for x in lp], "visible_camera": False})
    L.append({"type": "light", "name": "eyel", "shape": "point", "radius": 0.012, "energy": eye_energy,
              "color": [1.0, 0.6, 0.26], "translation": [0, 0.3, 0], "visible_camera": False})


SC_INFO = {}
LAMP_W = 350.0     # the dim warm glow round the lantern; the cone itself is the "beam" spot light


def camera(sc, name="cam"):
    sc["materials"]["lens"] = {"program": "std/camera", "inputs": {"lens": 35, "use_dof": True, "focus_distance": 3.0,
                                                                  "aperture_fstop": 2.8, "sensor_width": 36}}
    sc["nodes"].append({"type": "node", "name": "camtarget", "translation": [0, 0, -1]})
    sc["nodes"].append({"type": "camera", "name": name, "material": "lens", "target": "camtarget", "translation": [0, 1, 3]})


# ------------------------------------------------------------------ baking
def sample_times(t0, t1):
    n = int(round((t1 - t0) * FPS * SUB))
    return [t0 + i / (FPS * SUB) for i in range(n + 1)]


def bake_pip(sc, pose, times, prefix="pip", hidden=False):
    """Nodes for every part of Pip with tracks; returns per-sample (W, K) list for the audit."""
    tracks = []; samples = []
    mats_by_part = {k: v[1] for k, v in SC_PARTS.items()}
    per = {k: [] for k in SC_PARTS}
    for t in times:
        p = pose(t)
        W, K = A.pose_parts(p)
        samples.append((t, p, W, K))
        for k in SC_PARTS:
            per[k].append(W[k])
    for k in SC_PARTS:
        name = f"{prefix}_{k}"
        Tk, Rk, Sk = SC.track_keys(times, per[k])
        node = {"type": "mesh", "name": name, "geometry": SC.geom_key(k), "materials": [mats_by_part[k]],
                "translation": Tk[0][1], "rotation": Rk[0][1], "scale": Sk[0][1], "light_link_tags": ["pip"]}
        if k in ("dome", "dbeads", "beads", "flame", "core"):
            # Workaround: the eye glass and the rain beads cast no shadow, because a shadow ray cannot pass them
            # (vork 0.7.0 blocks direct light at transmissive surfaces): the flame's light would stay inside the eye
            # and every bead would cast a solid dot. The flame and its core are the light itself.
            node["visible_shadow"] = False
        sc["nodes"].append(node)
        for path, keys in (("translation", Tk), ("rotation", Rk), ("scale", Sk)):
            if not SC.is_static(keys):
                tracks.append({"path": ["nodes", name, path], "interpolation": "LINEAR", "keys": keys})
    # eye light follows the flame
    fl = [K['flame_world'] for (_, _, _, K) in samples]
    tracks.append({"path": ["nodes", "eyel", "translation"], "interpolation": "LINEAR",
                   "keys": [[round(t, 6), [round(float(x), 6) for x in f]] for t, f in zip(times, fl)]})
    sc["animation"].append({"tracks": tracks})
    return samples


def focus_depth(cam, tgt, point):
    """Depth of a world point along the forward axis of a camera at cam looking at tgt."""
    fwd = np.asarray(tgt, float) - np.asarray(cam, float)
    return float(np.dot(np.asarray(point, float) - np.asarray(cam, float), fwd / np.linalg.norm(fwd)))


def bake_camera(sc, cam_pos, cam_tgt, times, lens=None, fstop=None, focus=None):
    tp = [[round(t, 6), [round(float(x), 5) for x in cam_pos(t)]] for t in times]
    tt = [[round(t, 6), [round(float(x), 5) for x in cam_tgt(t)]] for t in times]
    tr = [{"path": ["nodes", "cam", "translation"], "interpolation": "LINEAR", "keys": tp},
          {"path": ["nodes", "camtarget", "translation"], "interpolation": "LINEAR", "keys": tt}]
    fd = []
    for t in times:
        # the lens focuses on a plane square to the view: bake the subject's depth along the camera's forward axis
        f = focus(t) if focus else cam_tgt(t)
        fd.append([round(t, 6), focus_depth(cam_pos(t), cam_tgt(t), f)])
    tr.append({"path": ["materials", "lens", "inputs", "focus_distance"], "interpolation": "LINEAR", "keys": fd})
    if lens is not None:
        tr.append({"path": ["materials", "lens", "inputs", "lens"], "interpolation": "LINEAR",
                   "keys": [[round(t, 6), float(lens(t))] for t in times]})
    if fstop is not None:
        sc["materials"]["lens"]["inputs"]["aperture_fstop"] = fstop
    sc["animation"].append({"tracks": tr})
    c0 = cam_pos(times[0]); g0 = cam_tgt(times[0])
    for n in sc["nodes"]:
        if n["name"] == "cam":
            n["translation"] = [float(x) for x in c0]
        if n["name"] == "camtarget":
            n["translation"] = [float(x) for x in g0]


def write(sc, name):
    path = os.path.join(BUILD, name + ".json")
    with open(path, "w") as f:
        json.dump(sc, f, separators=(",", ":"))
    return path


SC_PARTS = {}


def init():
    sc, info, parts = base_scene()
    SC_INFO.update(info); SC_PARTS.update(parts)
    return sc


def chimney_layer(pose, t0, t1):
    """Secondary motion: the chimney lags the body like a stiff spring (driven by the body's acceleration)."""
    dt = 1 / 480.0
    n = int((t1 - t0) / dt) + 3
    ts = np.array([t0 - dt + i * dt for i in range(n)])
    P = np.array([pose(t)['pos'] for t in ts])
    yaws = np.array([pose(t)['yaw'] for t in ts])
    acc = np.gradient(np.gradient(P, dt, axis=0), dt, axis=0)
    ang = np.zeros(2); vel = np.zeros(2); out = np.zeros((n, 2))
    w = 2 * math.pi * 6.0; z = 0.18
    for i in range(n):
        cy, sy = math.cos(yaws[i]), math.sin(yaws[i])
        ax_local = np.array([acc[i, 0] * cy - acc[i, 2] * sy, acc[i, 0] * sy + acc[i, 2] * cy])  # (x, z) in body frame
        drive = np.array([ax_local[1], -ax_local[0]]) * 0.012 + np.array([0, 0])
        drive[0] += -acc[i, 1] * 0.0
        a = -w * w * ang - 2 * z * w * vel - drive * w * w * 0.08
        vel += a * dt; ang += vel * dt
        ang = np.clip(ang, -0.5, 0.5)
        out[i] = ang

    def layer(p, t):
        f = (t - ts[0]) / dt
        i = int(np.clip(f, 0, n - 2)); a = f - i
        p['chim'] = out[i] * (1 - a) + out[i + 1] * a
    return layer


def moth_nodes(sc, moth, times):
    names = ["moth_fuzz", "moth_eyes", "moth_ant", "moth_wingL", "moth_wingR"]
    mats = {"moth_fuzz": "moth_fuzz", "moth_eyes": "moth_eye", "moth_ant": "moth_ant", "moth_wingL": "moth_wing", "moth_wingR": "moth_wing"}
    per = {k: [] for k in names}
    states = []
    for t in times:
        st = moth(t)
        if st is None:
            m = T(0, -50, 0); W = {k: m @ S(1e-4) for k in names}
        else:
            from shots import moth_parts
            W = moth_parts(st[0], st[1])
        states.append(st)
        for k in names:
            per[k].append(W[k])
    tracks = []
    for k in names:
        Tk, Rk, Sk = SC.track_keys(times, per[k])
        sc["nodes"].append({"type": "mesh", "name": k, "geometry": k, "materials": [mats[k]],
                            "translation": Tk[0][1], "rotation": Rk[0][1], "scale": Sk[0][1]})
        for path, keys in (("translation", Tk), ("rotation", Rk), ("scale", Sk)):
            if not SC.is_static(keys):
                tracks.append({"path": ["nodes", k, path], "interpolation": "LINEAR", "keys": keys})
    sc["animation"].append({"tracks": tracks})
    return states


def place_crates(sc, crates, anim, times):
    for n in sc["nodes"]:
        if n["name"].startswith("crate") and n["name"][5:].isdigit():
            i = int(n["name"][5:])
            pos, yaw = crates[i]
            n["translation"] = [float(x) for x in pos]; n["rotation"] = [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]
    if anim:
        i, fn = anim
        mats = [fn(t) for t in times]
        Tk, Rk, Sk = SC.track_keys(times, mats)
        sc["animation"].append({"tracks": [{"path": ["nodes", f"crate{i}", "translation"], "interpolation": "LINEAR", "keys": Tk},
                                           {"path": ["nodes", f"crate{i}", "rotation"], "interpolation": "LINEAR", "keys": Rk}]})


def lamp_tracks(sc, lamp, times, lamp_w=None):
    """Ignition 0..1 -> mantle emission (with a flash), lamp light energy (with a settling flicker)."""
    em, en = [], []
    for t in times:
        v = float(lamp(t))
        flash = 1.0 + 0.8 * math.exp(-max(v - 0.999, 0) * 0) * 0
        e = v
        em.append([round(t, 6), 260.0 * e])
        en.append([round(t, 6), (lamp_w or LAMP_W) * e])
    if max(x[1] for x in en) == 0:
        return
    if min(x[1] for x in en) == max(x[1] for x in en):
        for n in sc["nodes"]:
            if n["name"] == "lampl":
                n["energy"] = en[0][1]
        sc["materials"]["mantle"]["inputs"]["emission_luminance"] = em[0][1]
        return
    sc["animation"].append({"tracks": [
        {"path": ["materials", "mantle", "inputs", "emission_luminance"], "interpolation": "LINEAR", "keys": em},
        {"path": ["nodes", "lampl", "energy"], "interpolation": "LINEAR", "keys": en}]})


def build_shot(fn, res=(1920, 1080), sub=SUB):
    import copy
    import shots as SH
    base = BASE
    sh = fn()
    assert sh["name"] == shot_name(fn), f"{fn.__name__} builds shot {sh['name']}; name it shot{sh['name'][1:]}"
    sc = copy.deepcopy(base)
    dur = sh["dur"]
    times = [i / (FPS * sub) for i in range(int(round(dur * FPS * sub)) + 1)]
    pose = sh["pose"]
    chl = chimney_layer(pose, 0, dur)

    def pose2(t):
        p = pose(t); chl(p, t); return p
    samples = bake_pip(sc, pose2, times)
    cp, ct, lens, fst, focus = sh["cam"]
    sc["materials"]["lens"]["inputs"]["lens"] = float(lens(0))
    fcus = sh["cam"][4]
    bake_camera(sc, cp, ct, times, fstop=fst,
                focus=(lambda t: fcus(t, samples)) if callable(fcus) else (lambda t: focus_point(samples, t, cp)))
    if sh.get("clip_start"):
        sc["materials"]["lens"]["inputs"]["clip_start"] = sh["clip_start"]
    if sh.get("blades"):
        sc["materials"]["lens"]["inputs"]["aperture_blades"] = sh["blades"]
    extras(sc, sh, samples, times, dur, cp)
    place_crates(sc, sh["crates"], sh.get("crate_anim"), times)
    mstates = moth_nodes(sc, sh["moth"], times) if sh["moth"] else None
    lamp_tracks(sc, sh["lamp"], times, sh.get("lampw", LAMP_W))
    eye = sh["eye"]
    sc["animation"].append({"tracks": [
        {"path": ["nodes", "eyel", "energy"], "interpolation": "LINEAR",
         "keys": [[round(t, 6), float(eye(t)) * float(np.clip(samples[i][1]['flame'], 0.2, 2.5))] for i, t in enumerate(times)]},
        {"path": ["materials", "flame", "inputs", "emission_luminance"], "interpolation": "LINEAR",
         "keys": [[round(t, 6), 3.0 * float(np.clip(samples[i][1]['flame'], 0.2, 2.5))] for i, t in enumerate(times)]},
        {"path": ["materials", "air", "inputs", "phase"], "interpolation": "LINEAR",
         "keys": [[0.0, sh["fogphase"][0]], [dur, sh["fogphase"][1]]]}]})
    if sh.get("ember"):
        em = sh["ember"]
        sc["geometry"]["ember"] = {"std": "sphere", "radius": 0.006, "segments": 16, "rings": 8}
        sc["materials"]["embermat"] = {"inputs": {"base_color": [1, 0.8, 0.5], "emission_luminance": 600.0, "emission_color": [1.0, 0.6, 0.25]}}
        keys = []
        for t in times:
            e = em(t)
            keys.append([round(t, 6), [float(x) for x in (e if e is not None else np.array([0, -50, 0]))]])
        sc["nodes"].append({"type": "mesh", "name": "ember", "geometry": "ember", "materials": ["embermat"], "translation": keys[0][1]})
        sc["nodes"].append({"type": "light", "name": "emberl", "shape": "point", "radius": 0.006, "energy": 1.5,
                            "color": [1.0, 0.6, 0.25], "translation": keys[0][1], "visible_camera": False})
        sc["animation"].append({"tracks": [{"path": ["nodes", "ember", "translation"], "interpolation": "LINEAR", "keys": keys},
                                           {"path": ["nodes", "emberl", "translation"], "interpolation": "LINEAR", "keys": keys}]})
    for nm, mul in sh.get("lights", {}).items():
        for n in sc["nodes"]:
            if n["name"] == nm:
                n["energy"] = n["energy"] * mul
    if sh.get("downlight"):
        # the lantern's light falling through the fog onto the cobbles: a hidden warm area light just under the glass
        sc["nodes"].append({"type": "light", "name": "downlight", "shape": "rectangle", "size": 0.32, "size_y": 0.32,
                            "energy": sh["downlight"], "color": [1.0, 0.64, 0.3], "visible_camera": False,
                            "translation": [float(SP.LAMP[0]), SP.LAMP_H - 0.06, float(SP.LAMP[2])],
                            "rotation": list(A.quat(Rx(-math.pi / 2)))})
    if sh.get("lights_after"):
        t0, muls = sh["lights_after"]
        tr = []
        for nm, mul in muls.items():
            e0 = [n for n in sc["nodes"] if n["name"] == nm][0]["energy"]
            tr.append({"path": ["nodes", nm, "energy"], "interpolation": "LINEAR",
                       "keys": [[0.0, e0], [t0, e0], [t0 + 0.5, e0 * mul], [dur, e0 * mul]]})
        sc["animation"].append({"tracks": tr})
    # character rim: a soft cool light behind Pip, opposite the camera, lighting only Pip (light-linked)
    mid = samples[len(samples) // 2][1]['pos']
    cam_mid = cp(dur / 2)
    away = mid - cam_mid; away[1] = 0; away /= np.linalg.norm(away) + 1e-9
    rpos = mid + away * 1.1 + np.array([0, 0.9, 0]) + np.cross(away, [0, 1, 0]) * 0.4
    rim = sh.get("rim", 1.0)
    sc["nodes"].append({"type": "light", "name": "rim", "shape": "rectangle", "size": 0.5, "size_y": 0.5,
                        "energy": 7.0 * rim, "color": [0.62, 0.74, 1.0], "translation": [float(x) for x in rpos],
                        "target": [float(x) for x in mid], "illuminates": ["pip"], "visible_camera": False})
    link_lantern_shadows(sc)
    sc["render"]["duration"] = dur
    sc["render"]["resolution"] = list(res)
    path = write(sc, "shot_" + sh["name"])
    return sh, samples, mstates, path


def link_lantern_shadows(sc):
    """The lantern's lights sit inside the mantle and over the burner (tagged lantern_core in scene.py), and the
    ember's light flies into the mantle as it lights it: those two cast no shadow for these lights and the usual
    shadow for every other one. shadowed_by names casters by tag, so every untagged mesh gets the tag "set"."""
    for n in sc["nodes"]:
        if n["type"] == "mesh" and not n.get("light_link_tags"):
            n["light_link_tags"] = ["set"]
    casters = sorted({t for n in sc["nodes"] if n["type"] == "mesh" for t in n["light_link_tags"]} - {"lantern_core"})
    for n in sc["nodes"]:
        if n["type"] == "light" and n["name"] in ("lampl", "beam", "emberl"):
            n["shadowed_by"] = casters


def extras(sc, sh, samples, times, dur, cp):
    """Rain, the mouse, the lamp's beam."""
    import rain as RN, mouse as MS
    from mesh import Blob
    import shots as SH
    name = sh["name"]
    rng = np.random.default_rng(sum(map(ord, name)) * 7919)
    gfn = lambda x, z: SH.gh(x, z, 0.0) if (-1.69 < x < 1.69 and -4.99 < z < 0.99) else SP.COBBLE_TOP
    R = sh.get("rain")
    if R:
        blob = Blob(f"rain_{name}.bin")
        sc["geometry"].update(RN.geometries(blob))
        x0, x1, y0, y1, z0, z1 = R["box"]
        pip_t = np.array([s_[0] for s_ in samples]); pip_p = np.array([s_[1]['pos'] for s_ in samples])

        def shelter(P, d, speed, dur_):
            keep = np.ones(len(P), bool)
            yp = pip_p[:, 1].mean() + 0.17
            ts = (P[:, 1] - yp) / (speed * -d[1])
            valid = (ts >= 0) & (ts <= dur_)
            idx = np.clip(np.round(ts * FPS * SUB).astype(int), 0, len(pip_p) - 1)
            xz = P[:, [0, 2]] + d[[0, 2]][None] * speed * ts[:, None]
            dist = np.linalg.norm(xz - pip_p[idx][:, [0, 2]], axis=1)
            keep &= ~(valid & (dist < R.get("shelter", 0.26)))
            for (sx, sz, sr) in R.get("shelters", []):
                # streaks that would fall through the lantern: test where they cross the lantern's height
                tl = np.clip((P[:, 1] - (SP.LAMP_H + 0.3)) / (speed * -d[1]), 0, dur_)
                xl = P[:, 0] + d[0] * speed * tl
                keep &= ~((np.hypot(xl - sx, P[:, 2] - sz) < sr) & (P[:, 1] > SP.LAMP_H))
            return keep
        campath = [(t, np.asarray(cp(t))) for t in np.linspace(0, dur, 7)]
        dens = R.get("density", 60.0)
        tracks = []
        for li, (spd, frac) in enumerate(((RN.FALL * 0.88, 0.4), (RN.FALL, 0.35), (RN.FALL * 1.13, 0.25))):
            cols, travel = RN.streak_field(rng, R["box"], dens * frac, dur, spd, shelter, campath, f"rain{li}")
            if not cols["T"]:
                continue
            nm = f"rain{li}"
            attrs = {"TRANSLATION": blob.add(nm + ".iT", np.array(cols["T"]), "vec3"),
                     "ROTATION": blob.add(nm + ".iR", np.array(cols["R"]), "vec4"),
                     "SCALE": blob.add(nm + ".iS", np.array(cols["S"]), "vec3")}
            sc["nodes"].append({"type": "mesh", "name": nm, "geometry": "streak", "materials": ["rainstreak"],
                                "instances": {"attributes": attrs}, "visible_shadow": False})
            tracks.append({"path": ["nodes", nm, "translation"], "interpolation": "LINEAR",
                           "keys": [[0.0, [0, 0, 0]], [dur, [float(v) for v in travel]]]})
            print(f"  {name} rain layer {li}: {len(cols['T'])} streaks")
        sc["animation"].append({"tracks": tracks})
        nodes = []; tr = []
        if R.get("hits"):
            rate, a, b = R["hits"]
            n_, t_ = RN.pip_hits(rng, samples, None, rate, a, b, dur, "hit", extra=R.get("hit_extra", ()), face=cp(0.0))
            nodes += n_; tr += t_
        if R.get("ripples"):
            n_, t_ = RN.ripples(rng, R["ripples"][0], R["ripples"][1], dur, "rip"); nodes += n_; tr += t_
        if R.get("ground"):
            n_, t_ = RN.ground_splashes(rng, R["ground"][0], R["ground"][1], dur, "gsp", gfn); nodes += n_; tr += t_
        if R.get("drips"):
            n_, t_ = RN.drips(rng, R["drips"], dur, "drip", gfn); nodes += n_; tr += t_
        for n_ in nodes:
            n_["visible_shadow"] = False
        sc["nodes"] += nodes
        sc["animation"].append({"tracks": tr})
        print(f"  {name} rain: {len(nodes)} drop/splash nodes")
        blob.write(os.path.join(BUILD, f"rain_{name}.bin"))
        sc["buffers"].update(blob.buffers)
    M = sh.get("mouse")
    if M:
        names = list(MS.parts().keys()) + ["furbody", "furhead", "whisk"]
        mats = {k: v[1] for k, v in MS.parts().items()}
        mats.update({"furbody": "mouse_hair", "furhead": "mouse_hair", "whisk": "mouse_whisker"})
        carrier = {"furbody": "body", "furhead": "head"}
        per = {k: [] for k in names if k != "foot"}
        for i in range(4):
            per[f"foot{i}"] = []
        for t in times:
            W = MS.pose_parts(M.state(t), gfn)
            for k in per:
                per[k].append(W[carrier.get(k, k)])
        tracks = []
        for k, ms in per.items():
            geo = "mouse_foot" if k.startswith("foot") else "mouse_" + k
            mat = mats["foot"] if k.startswith("foot") else mats[k]
            Tk, Rk, Sk = SC.track_keys(times, ms)
            nm = "mouse_" + k
            sc["nodes"].append({"type": "mesh", "name": nm, "geometry": geo, "materials": [mat],
                                "translation": Tk[0][1], "rotation": Rk[0][1], "scale": Sk[0][1], "light_link_tags": ["mouse"]})
            for path, keys in (("translation", Tk), ("rotation", Rk), ("scale", Sk)):
                if not SC.is_static(keys):
                    tracks.append({"path": ["nodes", nm, path], "interpolation": "LINEAR", "keys": keys})
        sc["animation"].append({"tracks": tracks})
        # character lights for the mouse (light-linked, like Pip's rim): a cool rim from the bright fog behind it
        # and a faint warm fill from Pip's glow side, so the fur reads against the dark cobbles
        st0 = M.state(1.0); mp = np.array([st0['x'], SH.gh(st0['x'], st0['z'], 0.0) + 0.03, st0['z']])
        c0 = np.asarray(cp(1.0)); away = mp - c0; away[1] = 0; away /= np.linalg.norm(away)
        side = np.cross(away, [0, 1, 0])
        sc["nodes"].append({"type": "light", "name": "mrim", "shape": "rectangle", "size": 0.25, "size_y": 0.25,
                            "energy": 3.0, "color": [0.7, 0.8, 1.0], "translation": [float(v) for v in mp + away * 0.35 + np.array([0, 0.22, 0]) - side * 0.12],
                            "target": [float(v) for v in mp], "illuminates": ["mouse"], "visible_camera": False})
        sc["nodes"].append({"type": "light", "name": "mfill", "shape": "rectangle", "size": 0.3, "size_y": 0.3,
                            "energy": 0.8, "color": [1.0, 0.72, 0.45], "translation": [float(v) for v in mp - away * 0.25 + side * 0.3 + np.array([0, 0.12, 0])],
                            "target": [float(v) for v in mp], "illuminates": ["mouse"], "visible_camera": False})
    B = sh.get("beam")
    if B:
        # the lantern's cone: a spot at the mantle pointing down, lighting the fog, the rain and the cobbles
        mp = np.array([SP.LAMP[0], SP.LAMP_H + 0.195, SP.LAMP[2]])
        sc["nodes"].append({"type": "light", "name": "beam", "shape": "spot", "radius": 0.02, "energy": B["energy"],
                            "spot_size": B.get("size", 1.45), "spot_blend": B.get("blend", 0.35), "color": [1.0, 0.66, 0.34],
                            "translation": [float(x) for x in mp], "rotation": list(A.quat(Rx(-math.pi / 2))),
                            "visible_camera": False, **({"illuminates": B["illuminates"]} if "illuminates" in B else {})})
        if B.get("ramp"):
            t0 = B["ramp"]
            sc["animation"].append({"tracks": [{"path": ["nodes", "beam", "energy"], "interpolation": "LINEAR",
                                                "keys": [[0.0, 0.0], [t0, 0.0], [t0 + 0.12, B["energy"]], [dur, B["energy"]]]}]})
    if sh.get("fog"):
        for k, v in sh["fog"].items():
            sc["materials"]["air"]["inputs"][k] = v


def focus_point(samples, t, cp):
    """Focus on Pip's eye."""
    i = int(round(t * FPS * SUB))
    i = min(max(i, 0), len(samples) - 1)
    K = samples[i][3]
    return K['eye'][:3, 3]


BASE = None


def init_shots():
    global BASE
    import shots as SH
    BASE = init()
    fog_carrier(BASE)
    lights(BASE, False, 4.0)
    camera(BASE)
    SH.HF = SC_INFO["hf"]
    return BASE


def shot_name(f):
    """A shot's name from its function: shot1b -> s1b (build_shot checks it against the shot's own name)."""
    return "s" + f.__name__[len("shot"):]


if __name__ == "__main__":
    import shots2 as SH, audit
    # resolve the shot names before writing anything, so a typo cannot leave an empty or partial audit
    names = {shot_name(f): f for f in SH.ALL}
    unknown = [a for a in sys.argv[1:] if a not in names]
    if unknown:
        sys.exit(f"film.py: unknown shot {', '.join(unknown)}; the shots are {' '.join(names)}")
    chosen = [names[a] for a in dict.fromkeys(sys.argv[1:])] or SH.ALL
    os.makedirs(BUILD, exist_ok=True)
    for prog in ("fog.slang", "surf.slang"):     # the scenes name their shaders relative to themselves
        shutil.copy(os.path.join(SC.HERE, "shaders", prog), os.path.join(BUILD, prog))
    init_shots()
    rep = []
    for f in SH.ALL:
        if f in chosen:
            sh, samples, ms, path = build_shot(f)
            rep.append(audit.check(sh, samples, ms, SC_INFO))
            print(path)
    audit.report(rep)
