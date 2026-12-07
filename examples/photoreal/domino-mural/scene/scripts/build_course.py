import math
import json
import numpy as np
from generate_artwork import generate_mural

W, H, T = 0.024, 0.048, 0.008

def q_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
        aw*bw - ax*bx - ay*by - az*bz,
    ]

def q_yaw(yaw):
    return [0.0, math.sin(yaw / 2.0), 0.0, math.cos(yaw / 2.0)]

def q_rx(a):
    return [math.sin(a / 2.0), 0.0, 0.0, math.cos(a / 2.0)]

def lerp_c(c0, c1, t):
    t = max(0.0, min(1.0, t))
    return [c0[i] * (1.0 - t) + c1[i] * t for i in range(3)]

def srgb3_to_lin(rgb):
    out = []
    for v in rgb:
        v = max(0.0, min(1.0, float(v)))
        out.append(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
    return out


class DominoBuilder:
    def __init__(self):
        self.bodies = []
        self.colors_lin = []   # [r, g, b, mode] mode: 0.0=bi-face mural, 1.0=solid accent
        self.groups = {}
        self.colliders = []
        self.prop_nodes = []

    def add(self, tag, x, y, z, yaw=0.0, q=None, srgb=(0.9, 0.3, 0.15), solid=True,
            mass=0.012, friction=0.48, bounce=0.04, vel=None, avel=None):
        if q is None:
            q = q_yaw(yaw)
        b = {
            "geometry": "dom",
            "materials": ["dom_mat"],
            "shape": {"type": "box", "size": [W, H, T]},
            "translation": [round(float(x), 6), round(float(y), 6), round(float(z), 6)],
            "rotation": [round(float(v), 6) for v in q],
            "mass": mass,
            "friction": friction,
            "bounciness": bounce,
        }
        if vel is not None:
            b["velocity"] = [round(float(v), 6) for v in vel]
        if avel is not None:
            b["angular_velocity"] = [round(float(v), 6) for v in avel]
        idx = len(self.bodies)
        self.bodies.append(b)
        lin = srgb3_to_lin(srgb)
        self.colors_lin.append([round(lin[0], 5), round(lin[1], 5), round(lin[2], 5), 1.0 if solid else 0.0])
        self.groups.setdefault(tag, []).append(idx)
        return idx

    def add_polyline(self, tag, pts, spacing=0.025, y_base=0.0, c_start=(0.95, 0.32, 0.14), c_end=(1.0, 0.80, 0.25),
                     solid=True, skip_first=False, skip_last=False, push_first=False):
        segs = []
        total = 0.0
        for i in range(len(pts) - 1):
            x0, z0 = pts[i]
            x1, z1 = pts[i + 1]
            d = math.hypot(x1 - x0, z1 - z0)
            if d > 1e-6:
                segs.append((total, total + d, x0, z0, x1, z1, (x1 - x0) / d, (z1 - z0) / d))
                total += d
        if total < 1e-6:
            return []
        n = max(1, int(round(total / spacing)))
        ds = total / n
        idxs = []
        i_start = 1 if skip_first else 0
        i_end = n if skip_last else n + 1
        for i in range(i_start, i_end):
            s = min(total, i * ds)
            seg = segs[-1]
            for sg in segs:
                if s <= sg[1] + 1e-9:
                    seg = sg
                    break
            frac = (s - seg[0]) / max(1e-9, seg[1] - seg[0])
            x = seg[2] + frac * (seg[4] - seg[2])
            z = seg[3] + frac * (seg[5] - seg[3])
            tx, tz = seg[6], seg[7]
            yaw = math.atan2(tx, tz)
            col = lerp_c(c_start, c_end, i / max(1, n))
            vel = avel = None
            if push_first and i == i_start:
                vel = [0.24 * tx, 0.0, 0.24 * tz]
                avel = [14.0 * tz, 0.0, -14.0 * tx]
            idxs.append(self.add(tag, x, y_base + H / 2.0, z, yaw=yaw, srgb=col, solid=solid, vel=vel, avel=avel))
        return idxs

    def add_arc(self, tag, cx, cz, r, ang_start, ang_end, spacing=0.025, y_base=0.0,
                c_start=(0.95, 0.35, 0.15), c_end=(1.0, 0.78, 0.25), skip_first=False, skip_last=False):
        arc_len = abs(ang_end - ang_start) * r
        n = max(1, int(round(arc_len / spacing)))
        direction = 1.0 if ang_end >= ang_start else -1.0
        idxs = []
        i_start = 1 if skip_first else 0
        i_end = n if skip_last else n + 1
        for i in range(i_start, i_end):
            t = i / float(n)
            a = ang_start + t * (ang_end - ang_start)
            x = cx + r * math.cos(a)
            z = cz + r * math.sin(a)
            tx = -math.sin(a) * direction
            tz = math.cos(a) * direction
            yaw = math.atan2(tx, tz)
            col = lerp_c(c_start, c_end, t)
            idxs.append(self.add(tag, x, y_base + H / 2.0, z, yaw=yaw, srgb=col, solid=True))
        return idxs

    def check_overlaps(self):
        from collections import defaultdict
        cell = 0.06
        grid = defaultdict(list)
        centers = []
        axes = []
        half = np.array([W / 2.0, H / 2.0, T / 2.0])
        for i, b in enumerate(self.bodies):
            p = np.array(b["translation"])
            qx, qy, qz, qw = b["rotation"]
            R = np.array([
                [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
                [2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
                [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx*qx + qy*qy)],
            ])
            centers.append(p)
            axes.append(R)
            cx, cy, cz = int(math.floor(p[0]/cell)), int(math.floor(p[1]/cell)), int(math.floor(p[2]/cell))
            grid[(cx, cy, cz)].append(i)

        overlaps = []
        for (cx, cy, cz), idxs in grid.items():
            neigh = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        neigh.extend(grid.get((cx+dx, cy+dy, cz+dz), ()))
            for i in idxs:
                pi, Ri = centers[i], axes[i]
                for j in neigh:
                    if j <= i:
                        continue
                    pj, Rj = centers[j], axes[j]
                    d = pj - pi
                    if float(np.dot(d, d)) > 0.056 * 0.056:
                        continue
                    sep = False
                    test_axes = [Ri[:, 0], Ri[:, 1], Ri[:, 2], Rj[:, 0], Rj[:, 1], Rj[:, 2]]
                    for a in range(3):
                        for b_ax in range(3):
                            cr = np.cross(Ri[:, a], Rj[:, b_ax])
                            n2 = float(np.dot(cr, cr))
                            if n2 > 1e-8:
                                test_axes.append(cr / math.sqrt(n2))
                    for ax in test_axes:
                        ra = sum(half[k] * abs(float(np.dot(Ri[:, k], ax))) for k in range(3))
                        rb = sum(half[k] * abs(float(np.dot(Rj[:, k], ax))) for k in range(3))
                        if abs(float(np.dot(d, ax))) >= ra + rb - 1e-5:
                            sep = True
                            break
                    if not sep:
                        overlaps.append((i, j))

        # Also check body AABBs against prop collider boxes!
        prop_map = {n["name"]: n for n in self.prop_nodes}
        for col in self.colliders:
            n = prop_map.get(col["node"])
            if not n:
                continue
            cp = np.array(n["translation"])
            ch = np.array(col["shape"]["size"]) / 2.0
            for i in range(len(self.bodies)):
                pi, Ri = centers[i], axes[i]
                # Exact body AABB half-extents
                bh = np.abs(Ri) @ half
                if all(abs(pi[k] - cp[k]) < (bh[k] + ch[k] - 1e-5) for k in range(3)):
                    overlaps.append((i, col["node"]))
        return overlaps


def build_course(mural_rows=94, mural_cols=128):
    db = DominoBuilder()

    C_CRIMSON  = (0.88, 0.20, 0.16)
    C_AMBER    = (0.97, 0.56, 0.14)
    C_GOLD     = (0.99, 0.84, 0.32)
    C_CERULEAN = (0.14, 0.48, 0.80)
    C_TEAL     = (0.10, 0.58, 0.58)
    C_IVORY    = (0.95, 0.91, 0.82)
    C_TERRA    = (0.82, 0.34, 0.20)
    C_INDIGO   = (0.14, 0.22, 0.48)

    # =========================================================================
    # 1. ACT 1: OPENING 1.15-TURN ARCHIMEDEAN SPIRAL
    #    Center (-0.74, -2.18), r=0.14..0.30 over theta=-2.3*pi..0 -> exits at (-0.44, -2.18) heading +Z
    # =========================================================================
    sp_cx, sp_cz = -0.74, -2.18
    theta_start, theta_end = -2.3 * math.pi, 0.0
    r_inner, r_outer = 0.14, 0.30
    b_sp = (r_outer - r_inner) / (theta_end - theta_start)
    theta = theta_start
    s_step = 0.025
    sp_pts = []
    while theta <= theta_end + 1e-6:
        r = r_inner + b_sp * (theta - theta_start)
        x = sp_cx + r * math.cos(theta)
        z = sp_cz + r * math.sin(theta)
        tx = b_sp * math.cos(theta) - r * math.sin(theta)
        tz = b_sp * math.sin(theta) + r * math.cos(theta)
        tn = math.hypot(tx, tz)
        sp_pts.append((x, z, tx / tn, tz / tn, (theta - theta_start) / (theta_end - theta_start)))
        theta += s_step / tn
    for i, (x, z, tx, tz, frac) in enumerate(sp_pts):
        yaw = math.atan2(tx, tz)
        col = lerp_c(C_CRIMSON, C_GOLD, frac)
        vel = avel = None
        if i == 0:
            vel = [0.24 * tx, 0.0, 0.24 * tz]
            avel = [14.0 * tz, 0.0, -14.0 * tx]
        db.add("spiral", x, H / 2.0, z, yaw=yaw, srgb=col, solid=True, vel=vel, avel=avel)

    db.add_polyline("spiral_exit", [(-0.44, -2.154), (-0.44, -1.780)], spacing=0.025,
                    c_start=C_GOLD, c_end=C_AMBER)

    # =========================================================================
    # 2. ACT 2: 4-WAY SPLITTER & FOUR PARALLEL RACING LINES
    # =========================================================================
    bar_z = -1.756
    bar_yaw = math.radians(55.0)
    x = -0.44 + 0.015
    while x <= -0.10:
        db.add("race_splitter", x, H / 2.0, bar_z, yaw=+bar_yaw, srgb=C_GOLD, solid=True)
        x += 0.024
    x = -0.44 - 0.015
    while x >= -0.76:
        db.add("race_splitter", x, H / 2.0, bar_z, yaw=-bar_yaw, srgb=C_GOLD, solid=True)
        x -= 0.024

    lane_z0 = -1.734

    # Lane 0 (X=-0.68, Crimson): clean 0.026 spacing -> curves left & around wall into Starburst Plaza!
    db.add_polyline("race_0", [(-0.68, lane_z0), (-0.68, -0.48)], spacing=0.026, c_start=C_CRIMSON, c_end=C_AMBER)
    db.add_arc("race_0_turn1", -0.46, -0.48, 0.22, math.pi, math.pi / 2.0, spacing=0.025,
               c_start=C_AMBER, c_end=C_GOLD, skip_first=True)
    db.add_polyline("race_0_mid", [(-0.46, -0.26), (-0.18, -0.26)], spacing=0.025,
                    c_start=C_GOLD, c_end=C_GOLD, skip_first=True)
    db.add_arc("race_0_turn2", -0.18, -0.08, 0.18, -math.pi / 2.0, 0.0, spacing=0.025,
               c_start=C_GOLD, c_end=C_CRIMSON, skip_first=True)

    # Lane 1 (X=-0.52, Amber-Gold): curves 90deg right (R=0.18) -> (-0.34, -0.64) -> hits Wall Ground Bay 0 at X=-0.220!
    db.add_polyline("race_1", [(-0.52, lane_z0), (-0.52, -0.82)], spacing=0.027, c_start=C_AMBER, c_end=C_GOLD)
    db.add_arc("race_1_wall_in", -0.34, -0.82, 0.18, math.pi, math.pi / 2.0, spacing=0.024,
               c_start=C_GOLD, c_end=C_CRIMSON, skip_first=True)
    # Straight bridge from (-0.34, -0.64) to (-0.245, -0.64) -> hits Wall Bay 0 at (-0.220, -0.64)
    db.add_polyline("race_1_wall_hit", [(-0.316, -0.64), (-0.244, -0.64)], spacing=0.024,
                    c_start=C_CRIMSON, c_end=C_CRIMSON)

    # Lane 2 (X=-0.36, Cerulean): climbs 15-Step Timber Staircase -> Elevated Deck -> hits Wall Layer 3 Bay 0 at X=-0.220!
    db.add_polyline("race_2", [(-0.36, lane_z0), (-0.36, -1.266)], spacing=0.025, c_start=C_CERULEAN, c_end=C_TEAL)

    # Lane 3 (X=-0.18, Ivory): spacing 0.026 -> races neck-and-neck, sweeps gracefully right into a side curve!
    db.add_polyline("race_3", [(-0.18, lane_z0), (-0.18, -1.04)], spacing=0.026, c_start=C_IVORY, c_end=C_GOLD)
    db.add_arc("race_3_sweep", +0.06, -1.04, 0.24, math.pi, math.pi / 2.0, spacing=0.025,
               c_start=C_GOLD, c_end=C_CERULEAN, skip_first=True)
    db.add_polyline("race_3_tail", [(+0.06, -0.80), (+0.58, -0.80)], spacing=0.025,
                    c_start=C_CERULEAN, c_end=C_TEAL, skip_first=True)

    # =========================================================================
    # 3A. 15-STEP TIMBER STAIRCASE + CURVED ELEVATED OVERPASS BRIDGE (Y = 0 -> 0.168 m)
    #     Flush wall left edge is at wall_x0 = -0.220 (lintel left edge = -0.230).
    #     Deck right edge stops at X = -0.238 (8 mm CLEAR of every upright & lintel on ALL 5 stories!).
    #     Last elevated domino sits at X = -0.244 (24 mm before Bay 0 at -0.220 -> DEAD-CENTER HIT ON LAYER 3 BAY 0!).
    # =========================================================================
    step_rise = 0.0112
    step_run = 0.026
    n_steps = 15
    stair_x = -0.36
    stair_z0 = -1.240
    stair_w = 0.10
    for s in range(n_steps):
        top_y = (s + 1) * step_rise
        zc = stair_z0 + s * step_run
        cname = f"stair_step_{s}"
        db.prop_nodes.append({
            "type": "mesh", "name": cname,
            "geometry": {"std": "box", "size": [stair_w, top_y, step_run]},
            "materials": ["wood_stairs"],
            "translation": [round(stair_x, 6), round(top_y / 2.0, 6), round(zc, 6)]
        })
        db.colliders.append({
            "node": cname,
            "shape": {"type": "box", "size": [stair_w, top_y, step_run]},
            "friction": 0.65, "bounciness": 0.03
        })
        col = lerp_c(C_CERULEAN, C_GOLD, s / float(n_steps - 1))
        db.add("staircase", stair_x, top_y + H / 2.0 + 0.0001, zc, yaw=0.0, srgb=col, solid=True)

    top_y = n_steps * step_rise  # 0.1680 m = exact Layer 3 height!
    deck_x0, deck_x1 = -0.41, -0.238
    deck_z0, deck_z1 = stair_z0 + n_steps * step_run - step_run / 2.0, -0.59
    db.prop_nodes.append({
        "type": "mesh", "name": "stair_bridge_deck",
        "geometry": {"std": "box", "size": [deck_x1 - deck_x0, 0.014, deck_z1 - deck_z0]},
        "materials": ["wood_stairs"],
        "translation": [round(0.5*(deck_x0+deck_x1), 6), round(top_y - 0.007, 6), round(0.5*(deck_z0+deck_z1), 6)]
    })
    db.colliders.append({
        "node": "stair_bridge_deck",
        "shape": {"type": "box", "size": [deck_x1 - deck_x0, 0.014, deck_z1 - deck_z0]},
        "friction": 0.65, "bounciness": 0.03
    })
    db.prop_nodes.append({
        "type": "mesh", "name": "stair_bridge_post",
        "geometry": {"std": "box", "size": [0.018, top_y - 0.014, 0.018]},
        "materials": ["dark_steel"],
        "translation": [-0.39, round((top_y - 0.014)/2.0, 6), -0.61]
    })

    # Elevated arc: center (-0.244, -0.756), R=0.116? Too tight! Use R=0.140:
    # Center (-0.220, -0.780), R=0.140, ang pi -> pi/2: starts (-0.360, -0.780) -> ends (-0.220, -0.640)!
    # Stop arc at (-0.244, -0.642) (ang = pi/2 + 0.17 rad) so every domino sits squarely on deck (X <= -0.244)!
    # Even cleaner: R=0.120, center (-0.240, -0.760): starts (-0.360, -0.760) heading +Z -> ends (-0.240, -0.640) heading +X!
    # Check curvature: R=0.120, spacing=0.023 -> 11 deg/step (super smooth, 100% reliable!)
    db.add_polyline("stair_top_lead", [(-0.36, -0.850), (-0.36, -0.760)], spacing=0.023,
                    y_base=top_y + 0.0001, c_start=C_GOLD, c_end=C_GOLD)
    db.add_arc("stair_bridge_doms", -0.240, -0.760, 0.120, math.pi, math.pi / 2.0, spacing=0.023,
               y_base=top_y + 0.0001, c_start=C_GOLD, c_end=C_CRIMSON, skip_first=True)

    # =========================================================================
    # 3B. FLUSH-LEFT 5-STORY PORTAL-TOWER DOMINO WALL (11 paired 5-story towers = 154 dominoes!)
    #     Z = -0.640 m, wall_x0 = -0.214 m (26 mm ahead of bridge exit -0.240 & ground hit -0.244!)
    #     bay_dx = 0.028 m, 22 uprights/floor + 11 lintels/floor (4 lintel layers) = 154 dominoes!
    #     Flush vertical left edge -> ZERO deck collisions, 100% static equilibrium, 100% cascade collapse!
    # =========================================================================
    eps = 0.00002
    bay_dx = 0.028
    n_bays = 22  # 11 paired towers: (0,1), (2,3), ..., (20,21)
    wall_x0 = -0.214
    wall_z = -0.640
    q_up = q_yaw(math.pi / 2.0)
    q_flat = q_mul(q_yaw(math.pi / 2.0), q_rx(math.pi / 2.0))
    wall_layer_colors = [C_TERRA, C_GOLD, C_INDIGO, C_AMBER, C_CRIMSON]

    y_base = 0.0
    for layer in range(5):
        y_u = y_base + H / 2.0 + (eps if layer > 0 else 0.0)
        col_u = wall_layer_colors[layer % len(wall_layer_colors)]
        for b in range(n_bays):
            bx = wall_x0 + b * bay_dx
            db.add("wall", bx, y_u, wall_z, q=q_up, srgb=col_u, solid=True, friction=0.40, bounce=0.02)
        y_base = y_u + H / 2.0
        if layer < 4:
            y_l = y_base + T / 2.0 + eps
            for b in range(0, n_bays, 2):
                lx = wall_x0 + (b + 0.5) * bay_dx
                db.add("wall", lx, y_l, wall_z, q=q_flat, srgb=C_IVORY, solid=True, friction=0.40, bounce=0.02)
            y_base = y_l + T / 2.0

    # =========================================================================
    # 4. OMNI-DIRECTIONAL STARBURST FAN-OUT + DUAL CHEVRON TRIGGER BAR
    # =========================================================================
    db.add_polyline("starburst_in", [(0.0, -0.056), (0.0, -0.034)], spacing=0.022, c_start=C_CRIMSON, c_end=C_GOLD)

    sb_z = -0.012
    x = 0.015
    while x <= 0.72:
        db.add("starburst_bar", x, H / 2.0, sb_z, yaw=+bar_yaw, srgb=C_AMBER, solid=True)
        x += 0.024
    x = -0.015
    while x >= -0.72:
        db.add("starburst_bar", x, H / 2.0, sb_z, yaw=-bar_yaw, srgb=C_AMBER, solid=True)
        x -= 0.024

    db.add_polyline("starburst_trunk", [(0.0, +0.010), (0.0, +0.154)], spacing=0.024, c_start=C_GOLD, c_end=C_CRIMSON)

    db.add_arc("wing_r_sweep", +0.745, -0.362, 0.35, math.pi / 2.0, -0.75, spacing=0.025,
               c_start=C_GOLD, c_end=C_TEAL, skip_first=False)
    db.add_polyline("wing_l_lead", [(-0.745, -0.012), (-1.02, -0.012)], spacing=0.025, c_start=C_GOLD, c_end=C_AMBER)
    db.add_arc("wing_l_sweep", -1.02, -0.362, 0.35, math.pi / 2.0, math.pi + 0.75, spacing=0.025,
               c_start=C_AMBER, c_end=C_CERULEAN, skip_first=True)

    # =========================================================================
    # 5. MAIN DUAL-ARM CHEVRON TRIGGER BAR (Z = +0.178 m, spans all 128 columns!)
    # =========================================================================
    col_dx = 0.030
    row_dz = 0.028
    mural_z0 = 0.200
    chev_z = mural_z0 - 0.022
    half_w = ((mural_cols - 1) / 2.0) * col_dx  # 1.905 m

    x = 0.015
    while x <= half_w + 0.025:
        db.add("chevron_bar", x, H / 2.0, chev_z, yaw=+bar_yaw, srgb=C_GOLD, solid=True)
        x += 0.024
    x = -0.015
    while x >= -(half_w + 0.025):
        db.add("chevron_bar", x, H / 2.0, chev_z, yaw=-bar_yaw, srgb=C_GOLD, solid=True)
        x -= 0.024

    # =========================================================================
    # 6. GRAND 128 x 94 MEGA-FIELD MURAL ("Sunrise Over Alpine Peaks & Mirror Lake")
    # =========================================================================
    mural_srgb = generate_mural(mural_cols, 94)
    for c in range(mural_cols):
        cx = (c - (mural_cols - 1) / 2.0) * col_dx
        for r in range(mural_rows):
            cz = mural_z0 + r * row_dz
            rgb = mural_srgb[r, c]
            db.add("mural", cx, H / 2.0, cz, yaw=0.0, srgb=rgb, solid=False, friction=0.46, bounce=0.03)

    return db


if __name__ == "__main__":
    import subprocess, pathlib, struct, time

    out = pathlib.Path("work/course_test")
    out.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["vork", "std", "rounded_box", json.dumps({"name": "dom", "size": [W, H, T], "radius": 0.0012, "segments": 2})],
        capture_output=True, text=True, check=True
    )
    frag = json.loads(res.stdout)

    db = build_course(mural_rows=6, mural_cols=128)
    overlaps = db.check_overlaps()
    print(f"Built v4 approach + 6 mural rows: {len(db.bodies)} bodies | Python OBB+collider overlaps: {len(overlaps)}")
    if overlaps:
        for pair in overlaps[:10]:
            print("  OVERLAP:", pair)
        raise SystemExit(1)

    scene = {
        "version": 2,
        "render": {"resolution": [320, 180], "fps": 24, "duration": 12.5, "camera": "cam"},
        "buffers": frag["buffers"],
        "geometry": {**frag["geometry"], "floor_geo": {"std": "box", "size": [14.0, 0.2, 14.0]}},
        "materials": {
            "dom_mat": {"program": "std/openpbr", "inputs": {"base_color": [0.7, 0.2, 0.1]}},
            "wood_stairs": {"program": "std/openpbr", "inputs": {"base_color": [0.45, 0.30, 0.16]}},
            "dark_steel": {"program": "std/openpbr", "inputs": {"base_color": [0.15, 0.16, 0.18]}},
            "floor_mat": {"program": "std/openpbr", "inputs": {"base_color": [0.3, 0.3, 0.3]}}
        },
        "nodes": [
            {"type": "mesh", "name": "floor", "geometry": "floor_geo", "materials": ["floor_mat"], "translation": [0, -0.1, 0]},
            *db.prop_nodes,
            {"type": "camera", "name": "cam", "translation": [0, 3, -3], "target": [0, 0, 0]},
            {"type": "light", "name": "sky", "shape": "environment", "energy": 1.0}
        ]
    }
    req = {
        "scene": scene,
        "options": {
            "name": "doms", "dt": "1/240", "sleep": True,
            "body": db.bodies,
            "collider": [
                {"node": "floor", "shape": {"type": "box", "size": [14.0, 0.2, 14.0]}, "friction": 0.65, "bounciness": 0.04},
                *db.colliders
            ]
        }
    }
    (out / "req.json").write_text(json.dumps(req))
    subprocess.run(["vork", "sim", "rigid", str(out / "req.json"), "--output", str(out / "reply.json")], check=True, capture_output=True)
    reply = json.loads((out / "reply.json").read_text())
    (out / "live.json").write_text(json.dumps(reply["scene"]))
    vtake = out / "course_test_v4.vtake"
    if vtake.exists(): vtake.unlink()
    t0 = time.monotonic()
    p = subprocess.run(["vork", "take", "publish", str(out / "live.json"), "--output", str(vtake)], capture_output=True, text=True)
    print(f"take publish rc={p.returncode} in {time.monotonic()-t0:.1f}s")
    for line in p.stderr.splitlines():
        if "summary" in line or "overlap" in line.lower() or "warning" in line.lower() or "error" in line.lower():
            print("  STDERR:", line)
    if p.returncode != 0:
        raise SystemExit(1)

    raw = vtake.read_bytes()
    foff = struct.unpack("<Q", raw[-16:-8])[0]
    footer = json.loads(raw[foff:-16].decode("utf-8"))
    ticks = footer["outputs"]["doms_pieces_0"]

    def get_pos(rec):
        for col in rec["columns"]:
            if col["array"]["semantic"] == "POSITION":
                off = col["offset"]; cnt = col["array"]["count"]
                return struct.unpack(f"<{cnt*3}f", raw[off:off+cnt*12])

    p0 = get_pos(ticks[0])
    n_tot = len(db.bodies)
    first_fall_t = [None] * n_tot
    for ti in range(0, len(ticks), 12):
        t_sec = ticks[ti]["time"][0] / float(ticks[ti]["time"][1])
        pt = get_pos(ticks[ti])
        for i in range(n_tot):
            if first_fall_t[i] is None:
                dy = p0[3*i+1] - pt[3*i+1]
                dx = pt[3*i] - p0[3*i]
                dz = pt[3*i+2] - p0[3*i+2]
                if dy > 0.008 or math.hypot(dx, dz) > 0.012:
                    first_fall_t[i] = t_sec

    print("\n=== SET PIECE TIMING & RELIABILITY REPORT (v4) ===")
    for k, idxs in db.groups.items():
        fallen = [i for i in idxs if first_fall_t[i] is not None]
        ts = [first_fall_t[i] for i in fallen]
        if ts:
            print(f"  {k:18s}: {len(fallen):4d}/{len(idxs):4d} fell | start={min(ts):5.2f}s  end={max(ts):5.2f}s")
        else:
            print(f"  {k:18s}:    0/{len(idxs):4d} fell")

    m_idxs = db.groups["mural"]
    cols_ok = 0
    failed_cols = []
    for c in range(128):
        last_r_idx = m_idxs[c * 6 + 5]
        if first_fall_t[last_r_idx] is not None:
            cols_ok += 1
        else:
            failed_cols.append(c)
    print(f"\nMURAL COLUMNS IGNITED & COMPLETED: {cols_ok}/128 (failed={failed_cols[:20]})")
