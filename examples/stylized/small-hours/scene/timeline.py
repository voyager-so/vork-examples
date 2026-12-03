"""The time-lapse: noon to night over the town, shot through the tilt lens.

    python scene/timeline.py OUT.json [--cam tower|market] [--duration S]   (gen.py runs this for both shots)

The clock drives sun, sky, exposure, windows, lamps, headlights, crowds and the tower clock.  Cars, walkers and the
market crowd move like a real time-lapse: positions are re-sampled every few frames (cars at 12 fps, people at 8 fps)
and hold in between; the camera move stays smooth."""
import json, math, os, sys
import numpy as np
import parts as S2
import town as TW
from common import sky, sun_at, axis_angle, quat_from_basis, yaw_quat

SC = TW.SCALE
FPS = 24
CLOCK = [(0.0, 12.4), (8.0, 16.4), (13.0, 19.0), (16.0, 20.2), (19.0, 21.3), (22.0, 22.4)]
CAR_STEP = 2      # frames per car position
PEOPLE_STEP = 3   # frames per crowd position


def hours_at(t):
    ts, hs = zip(*CLOCK)
    w = np.linspace(-0.4, 0.4, 17)
    return float(np.mean(np.interp(np.clip(t + w, ts[0], ts[-1]), ts, hs)))


def exposure_for(el_deg):
    # stops by sun elevation, measured on this scene (mean display level 25-65 everywhere): bright day pulled down for
    # the saturated graded look, opened wide through blue hour while the sky dims faster than the windows come on
    return float(np.interp(el_deg, [-28, -20, -15, -12, -10, -8, -6, -4, -2, 0, 2.6, 5, 10, 20, 30, 60],
                           [0.3, 0.5, 1.0, 1.4, 1.65, 1.9, 2.3, 2.6, 2.1, 0.5, -0.04, -0.45, -1.22, -2.6, -3.5, -4.2]))


SKY_FLOOR = -0.045


def sky_gain(el):
    day = float(np.interp(el, [0.0, 0.15, 0.4], [1.0, 0.8, 0.32]))
    return day + 1.4 * float(np.clip(-el / 0.12, 0.0, 1.0))


def sky_tint(el):
    k = float(np.clip(-el / 0.09, 0.0, 1.0))
    return [1.0 - 0.6 * k, 1.0 - 0.45 * k, 1.0]


def night_clock(h):
    return float(np.clip((h - 18.75) / 2.5, 0.0, 1.25))


CAMS = {
    # model metres; the square is near (-0.31, 0, -0.17), the tower near (-0.21, 0, -0.03)
    "tower": {"keys": [(8.0, [0.86, 1.24, -1.68], [-0.37, 0.13, -0.10]), (22.0, [0.74, 1.15, -1.52], [-0.365, 0.16, -0.105])],
              "lens": 60, "fstop": 1.4, "tilt": 0.45, "focus_at": [-0.33, 0.02, -0.21]},
    "market": {"keys": [(0.0, [-0.25, 2.05, 0.24], [-0.317, 0.0, -0.31]), (8.0, [-0.255, 1.88, 0.20], [-0.317, 0.0, -0.31])],
               "lens": 60, "fstop": 1.4, "tilt": 0.3, "focus_at": [-0.317, 0.0, -0.31]},
}


def loop_at(loop, s):
    pts = [np.array([x, 0.0, z]) for x, z in loop]
    segs = [(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    lens = [np.linalg.norm(b - a) for a, b in segs]
    L = sum(lens)
    s %= L
    for (a, b), l in zip(segs, lens):
        if s <= l:
            return a + (b - a) * (s / l), (b - a) / l
        s -= l
    return segs[-1][1], (segs[-1][1] - segs[-1][0]) / lens[-1]


def loop_len(loop):
    return sum(math.hypot(loop[(i + 1) % 4][0] - loop[i][0], loop[(i + 1) % 4][1] - loop[i][1]) for i in range(4))


def build(out, cam="tower", duration=22.0, seed=7, res=(1920, 1080), car_speed=11.0, walk_speed=2.2):
    T, pk, geom, kids = S2.build_parts(seed)
    sc = S2.base_scene(T, kids, res=res, duration=duration, fps=FPS)
    mats, nodes = sc["materials"], sc["nodes"]
    town = nodes[0]["children"]
    c = CAMS[cam] if isinstance(cam, str) else cam
    k0 = c["keys"][0]
    nodes.append({"type": "node", "name": "cam_aim", "translation": k0[2]})
    nodes.append({"type": "node", "name": "focus_pt", "translation": c.get("focus_at", k0[2])})
    nodes.append(S2.camera_node({"pos": k0[1], "lens": c["lens"], "fstop": c["fstop"], "tilt": c.get("tilt", 0.0)}))
    tracks = []
    if len(c["keys"]) > 1:
        tracks.append({"path": ["nodes", "cam", "translation"], "interpolation": "CUBICSPLINE", "keys": [[t, p] for t, p, _ in c["keys"]]})
        tracks.append({"path": ["nodes", "cam_aim", "translation"], "interpolation": "CUBICSPLINE", "keys": [[t, a] for t, _, a in c["keys"]]})
    nodes.append({"type": "light", "name": "sky", "shape": "environment", "material": "sky", "energy": 1.0, "color": [1, 1, 1]})
    nodes.append({"type": "light", "name": "sun", "shape": "sun", "energy": 100.0, "color": [1, 1, 1], "angle": 0.0095})
    mats["sky"] = {"program": "std/sky", "inputs": {"sun_elevation": 0.5, "sun_rotation": 0.0}}

    ts = np.round(np.arange(0.0, duration + 1e-6, 0.125), 4)
    K = {k: [] for k in ("srot", "sen", "scol", "sky_el", "sky_rot", "sky_gain", "sky_tint", "exp", "night")}
    prev_q = None
    for t in ts:
        h = hours_at(t)
        el, rot = sun_at(h)
        energy, colour, q = sky(max(el, -0.08), rot)
        if prev_q is not None and np.dot(prev_q, q) < 0:
            q = [-v for v in q]
        prev_q = q
        K["srot"].append([float(t), q]); K["sen"].append([float(t), float(energy)]); K["scol"].append([float(t), colour])
        K["sky_el"].append([float(t), max(el, SKY_FLOOR)]); K["sky_rot"].append([float(t), rot])
        K["sky_gain"].append([float(t), sky_gain(el)]); K["sky_tint"].append([float(t), sky_tint(el)])
        K["exp"].append([float(t), exposure_for(math.degrees(el))]); K["night"].append([float(t), night_clock(h)])
    tracks += [
        {"path": ["nodes", "sun", "rotation"], "keys": K["srot"]}, {"path": ["nodes", "sun", "energy"], "keys": K["sen"]},
        {"path": ["nodes", "sun", "color"], "keys": K["scol"]}, {"path": ["nodes", "sky", "energy"], "keys": K["sky_gain"]},
        {"path": ["nodes", "sky", "color"], "keys": K["sky_tint"]},
        {"path": ["materials", "sky", "inputs", "sun_elevation"], "keys": K["sky_el"]},
        {"path": ["materials", "sky", "inputs", "sun_rotation"], "keys": K["sky_rot"]},
        {"path": ["materials", "view", "inputs", "exposure"], "keys": K["exp"]},
        {"path": ["materials", "windows", "inputs", "night"], "keys": K["night"]},
    ]

    def t_of(hour):
        return float(np.interp(hour, [hours_at(t) for t in ts], ts))

    # lamps come up in a ripple a little after sunset
    t_lamp = t_of(20.05)
    rng = np.random.default_rng(9)
    tracks.append({"path": ["materials", "lampglass", "inputs", "emission_luminance"],
                   "keys": [[0.0, 0.0], [t_lamp, 0.0], [t_lamp + 0.25, 2.5], [t_lamp + 0.6, 7.0]]})
    for k, p in enumerate(T.lamps):
        on = t_lamp + rng.uniform(0.0, 0.5)
        E = 0.05
        town.append({"type": "light", "name": f"lamp{k}", "shape": "point", "radius": 0.0,
                     "translation": [float(v) for v in p - np.array([0, 0.25, 0])], "color": [1.0, 0.68, 0.38], "energy": 0.0})
        tracks.append({"path": ["nodes", f"lamp{k}", "energy"],
                       "keys": [[0.0, 0.0], [on, 0.0], [on + 0.08, E * 0.6], [on + 0.16, E * 0.2], [on + 0.5, E]]})
    t_head = t_of(19.5)
    tracks.append({"path": ["materials", "headlight", "inputs", "emission_luminance"], "keys": [[0.0, 0.0], [t_head, 0.0], [t_head + 0.3, 25.0]]})
    tracks.append({"path": ["materials", "taillight", "inputs", "emission_luminance"], "keys": [[0.0, 0.0], [t_head, 0.0], [t_head + 0.3, 6.0]]})

    # the tower clock tells the time
    for k, (c0, nrm, ex) in enumerate(T.clock):
        for hand, geo in (("h", "clock_hand_h"), ("m", "clock_hand_m")):
            ln = 1.05 if hand == "h" else 1.6
            town.append({"type": "node", "name": f"clk{k}{hand}", "translation": [float(v) for v in c0 + nrm * (0.05 if hand == 'h' else 0.1)],
                         "rotation": quat_from_basis(ex, nrm),
                         "children": [{"type": "node", "name": f"clk{k}{hand}_spin",
                                       "children": [{"type": "mesh", "name": f"clk{k}{hand}_m", "geometry": geo,
                                                     "materials": ["clock_hand"], "translation": [0, ln / 2 - 0.15, 0]}]}]})
            keys, prev = [], None
            for t in ts:
                h = hours_at(t)
                ang = 2 * math.pi * ((h % 12) / 12 if hand == "h" else (h % 1))
                q = axis_angle([0, 0, 1], -ang)
                if prev is not None and np.dot(prev, q) < 0:
                    q = [-v for v in q]
                prev = q
                keys.append([float(t), q])
            tracks.append({"path": ["nodes", f"clk{k}{hand}_spin", "rotation"], "keys": keys})
    geom["clock_hand_h"] = {"std": "box", "size": [0.16, 1.05, 0.06]}
    geom["clock_hand_m"] = {"std": "box", "size": [0.11, 1.6, 0.06]}

    # cars: stepped positions round their loops, more traffic by day than at night
    rng = np.random.default_rng(5)
    ci = 0
    car_dt = CAR_STEP / FPS
    steps = np.arange(0.0, duration, car_dt)
    for lp in T.car_loops:
        L = loop_len(lp)
        ncar = int(L / 24)
        for k in range(ncar):
            name = f"car{ci}"
            kind = S2.CAR_KINDS[int(rng.choice(4, p=[0.4, 0.25, 0.2, 0.15]))]
            mats[f"carpaint{ci}"] = S2.car_material(int(rng.integers(0, 64)))
            cm = [f"carpaint{ci}" if m == "carpaint" else m for m in T.car_mats[kind]]
            town.append({"type": "node", "name": name, "children": [
                {"type": "mesh", "name": name + "_m", "geometry": f"car_{kind}", "materials": cm}]})
            s0 = L * k / ncar + rng.uniform(0, L / ncar * 0.6)
            sp = car_speed * rng.uniform(0.8, 1.15)
            tk, rk, prev = [], [], None
            s = s0
            for t in steps:
                # occasional stop: the car holds for a few steps (a junction, a parking manoeuvre)
                if rng.random() < 0.03:
                    hold = 0
                else:
                    s += sp * car_dt * (1.0 + 0.25 * rng.normal())
                p, d = loop_at(lp, s)
                tk.append([round(float(t), 4), [round(float(v), 3) for v in p]])
                q = yaw_quat(d[0], d[2])
                if prev is not None and np.dot(prev, q) < 0:
                    q = [-v for v in q]
                prev = q
                rk.append([round(float(t), 4), [round(v, 5) for v in q]])
            # leave the streets as the evening empties: hidden after its own bedtime
            bed = t_of(rng.uniform(20.3, 22.4))
            tracks += [{"path": ["nodes", name, "translation"], "interpolation": "STEP", "keys": tk},
                       {"path": ["nodes", name, "rotation"], "interpolation": "STEP", "keys": rk},
                       {"path": ["nodes", name, "visible"], "interpolation": "STEP", "keys": [[0.0, True], [bed, False]]}]
            ci += 1

    # people: walkers round the pavements of blocks near the square, and the market crowd, re-sampled every 3 frames
    sqx0, sqx1, sqz0, sqz1 = T.sq[0] + 3.3, T.sq[1] - 4.5, T.sq[2] + 3.3, T.sq[3] - 3.3
    sqc = np.array([(sqx0 + sqx1) / 2, (sqz0 + sqz1) / 2])
    near = [b for b in T.blocks if math.hypot((b[0] + b[1]) / 2 - sqc[0], (b[2] + b[3]) / 2 - sqc[1]) < 95]
    walkers = []
    for (x0, x1, z0, z1) in near:
        o = 0.9 + 0.0
        lp = [(x0 - o, z0 - o), (x1 + o, z0 - o), (x1 + o, z1 + o), (x0 - o, z1 + o)]
        L = loop_len(lp)
        for _ in range(int(L / 9)):
            walkers.append((lp, rng.uniform(0, L), rng.choice([-1, 1]) * walk_speed * rng.uniform(0.7, 1.3), rng.uniform(-0.45, 0.45),
                            rng.uniform(12.6, 22.0), S2.person_colours(rng)))
    # the square: strollers across it and people standing at stalls and the fountain
    crowd = [(x, z, yaw, S2.person_colours(rng)) for x, z, g, yaw in T.people]
    for _ in range(90):
        walkers.append(([(sqx0 + 2, sqz0 + 2), (sqx1 - 2, sqz0 + 2), (sqx1 - 2, sqz1 - 2), (sqx0 + 2, sqz1 - 2)],
                        rng.uniform(0, 200), rng.choice([-1, 1]) * walk_speed * rng.uniform(0.5, 1.1), rng.uniform(-9, 9),
                        rng.uniform(19.0, 21.8), S2.person_colours(rng)))
    pdt = PEOPLE_STEP / FPS
    ptimes = np.arange(0.0, duration, pdt)
    wcol_rng_seed = 77
    for si, t in enumerate(ptimes):
        h = hours_at(t)
        pts = []
        for (lp, s0, v, lat, bed, pc) in walkers:
            if h > bed:
                continue
            s = s0 + v * t
            p, d = loop_at(lp, s)
            side = np.array([-d[2], 0, d[0]])
            p = p + side * lat
            yaw = math.atan2(d[0], d[2]) * (1 if v > 0 else 1) + (0 if v > 0 else math.pi)
            pts.append((p[0], p[2], yaw, pc))
        cr = []
        dens = float(np.interp(h, [12, 18.5, 20.5, 22], [1.0, 0.9, 0.35, 0.08]))
        r2 = np.random.default_rng(1000 + si)
        for j, (x, z, yaw, pc) in enumerate(crowd):
            r_keep = np.random.default_rng(j).random()
            if r_keep > dens:
                continue
            jit = r2.normal(0, 0.12, 2)
            cr.append((x + jit[0], z + jit[1], yaw + r2.normal(0, 0.3), pc))
        node = {"type": "node", "name": f"crowd{si}", "visible": si == 0, "children": []}
        if pts:
            node["children"].append(S2.people_instances(pk, f"walk{si}", pts, pose="walk" if si % 2 == 0 else "stand", T=T))
        if cr:
            node["children"].append(S2.people_instances(pk, f"stand{si}", cr, pose="stand", T=T))
        town.append(node)
        keys = [[0.0, si == 0]]
        if si > 0:
            keys.append([round(float(t), 4), True])
        if t + pdt < duration:
            keys.append([round(float(t + pdt), 4), False])
        tracks.append({"path": ["nodes", f"crowd{si}", "visible"], "interpolation": "STEP", "keys": keys})

    sc["animation"] = [{"name": "day", "tracks": tracks}]
    sc["buffers"] = pk.buffers
    pk.write(os.path.join(os.path.dirname(os.path.abspath(out)), "town.bin"))
    with open(out, "w") as f:
        json.dump(sc, f)
    return sc, T


if __name__ == "__main__":
    a = sys.argv[1:]
    cam = "tower"
    if "--cam" in a:
        cam = a[a.index("--cam") + 1]
        if cam.startswith("{"):
            cam = json.loads(cam)
    dur = float(a[a.index("--duration") + 1]) if "--duration" in a else 22.0
    sc, T = build(a[0], cam, duration=dur)
    print(a[0], T.stats, "tris", T.ntri, "tracks", len(sc["animation"][0]["tracks"]), "parked", len(T.parked),
          {round(t, 1): round(hours_at(t), 2) for t in (0, 5, 10, 13, 16, 20)})
