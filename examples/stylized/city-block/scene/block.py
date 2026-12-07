"""The set and the rigid bodies: a tabletop city block in metres, about 2 m of street.

Block.build_all() returns the scene before simulation (street, ramp, lamps, skyline, lights, fog box,
materials) and fills .bodies and .colliders, the options `vork sim rigid` takes. Every body starts
0.25 mm above what it rests on, and verify_no_overlaps() refuses a layout with overlapping boxes.
"""
import math

SIM_DT = 1.0 / 480.0
SIM_DURATION = 3.30    # seconds simulated at real gravity
PLAYBACK_SPEED = 0.28  # the take is played at 0.28x, like an 86 fps camera shown at 24 fps
FPS = 24
GRAVITY_Y = -9.81
Y_SIDEWALK = 0.014
GAP_Y = 0.00025      # 0.25 mm vertical clearance, so no body overlaps another at the start
GAP_H = 0.0008       # 0.8 mm horizontal brick mortar joint clearance

# Poly Haven 2k maps, fetched to assets/tex/ and copied to generated/tex/.
TEXTURES = [f"{name}_{kind}_2k.jpg"
            for name in ("asphalt_05", "concrete_floor_01", "plaster_grey_04", "metal_plate_02", "rust_coarse_01")
            for kind in ("diff", "rough", "nor_gl")]


def quat_from_axis_angle(axis, angle_rad):
    ax, ay, az = axis
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    ax, ay, az = ax / norm, ay / norm, az / norm
    s = math.sin(angle_rad * 0.5)
    c = math.cos(angle_rad * 0.5)
    return [ax * s, ay * s, az * s, c]


def quat_from_lookat(eye, target, up=(0.0, 1.0, 0.0)):
    fx = target[0] - eye[0]
    fy = target[1] - eye[1]
    fz = target[2] - eye[2]
    fl = math.sqrt(fx * fx + fy * fy + fz * fz)
    zx, zy, zz = -fx / fl, -fy / fl, -fz / fl
    rx = up[1] * zz - up[2] * zy
    ry = up[2] * zx - up[0] * zz
    rz = up[0] * zy - up[1] * zx
    rl = math.sqrt(rx * rx + ry * ry + rz * rz)
    rx, ry, rz = rx / rl, ry / rl, rz / rl
    ux = zy * rz - zz * ry
    uy = zz * rx - zx * rz
    uz = zx * ry - zy * rx
    m00, m01, m02 = rx, ux, zx
    m10, m11, m12 = ry, uy, zy
    m20, m21, m22 = rz, uz, zz
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    return [x, y, z, w]


def smoothstep_pose(t, t0, t1, p0, p1):
    u = max(0.0, min(1.0, (t - t0) / (t1 - t0)))
    s = u * u * (3.0 - 2.0 * u)
    return [p0[i] + (p1[i] - p0[i]) * s for i in range(3)]


def check_camera_limits(name, samples_pos, samples_tgt, dt):
    max_speed = 0.0
    max_ang_vel = 0.0
    max_ang_acc = 0.0
    prev_ang_vel = 0.0
    prev_dir = None
    for i in range(len(samples_pos)):
        p = samples_pos[i]
        t = samples_tgt[i]
        dx, dy, dz = t[0] - p[0], t[1] - p[1], t[2] - p[2]
        l = math.sqrt(dx * dx + dy * dy + dz * dz)
        d = (dx / l, dy / l, dz / l)
        if i > 0:
            p0 = samples_pos[i - 1]
            spd = math.sqrt(sum((p[k] - p0[k]) ** 2 for k in range(3))) / dt
            max_speed = max(max_speed, spd)
            dot = max(-1.0, min(1.0, sum(d[k] * prev_dir[k] for k in range(3))))
            ang_vel = math.degrees(math.acos(dot)) / dt
            max_ang_vel = max(max_ang_vel, ang_vel)
            if i > 1:
                ang_acc = abs(ang_vel - prev_ang_vel) / dt
                max_ang_acc = max(max_ang_acc, ang_acc)
            prev_ang_vel = ang_vel
        prev_dir = d
    print(f"camera {name}: max speed {max_speed:.4f} m/s, max turn {max_ang_vel:.2f} deg/s, max turn accel {max_ang_acc:.2f} deg/s^2")
    assert max_ang_vel < 20.0, f"camera {name} turns faster than 20 deg/s"
    return {"max_trans_m_s": round(max_speed, 4), "max_ang_vel_deg_s": round(max_ang_vel, 2), "max_ang_acc_deg_s2": round(max_ang_acc, 2)}


class Block:
    def __init__(self):
        self.geometries = {}
        self.materials = {}
        self.buffers = {}
        self.bodies = []
        self.body_tags = []
        self.static_nodes = []
        self.colliders = []
        self.lights = []

    def add_rounded_box_geo(self, name, size, radius=0.0018, segments=4):
        if name not in self.geometries:
            r = min(radius, min(size) * 0.25)
            self.geometries[name] = {
                "std": "rounded_box",
                "size": [round(v, 5) for v in size],
                "radius": round(r, 5),
                "segments": segments,
            }

    def add_box_body(self, geo_name, size, mat_name, pos, mass, friction=0.62, bounciness=0.03,
                     velocity=None, angular_velocity=None, rotation=None, tag="", radius=0.0016):
        self.add_rounded_box_geo(geo_name, size, radius=radius, segments=4)
        b = {
            "geometry": geo_name,
            "materials": [mat_name],
            "shape": {"type": "box", "size": [round(v, 5) for v in size]},
            "translation": [round(v, 5) for v in pos],
            "mass": round(mass, 5),
            "friction": friction,
            "bounciness": bounciness,
        }
        if rotation is not None:
            b["rotation"] = [round(v, 6) for v in rotation]
        if velocity is not None:
            b["velocity"] = [round(v, 5) for v in velocity]
        if angular_velocity is not None:
            b["angular_velocity"] = [round(v, 5) for v in angular_velocity]
        self.bodies.append(b)
        self.body_tags.append(tag or geo_name)

    def add_sphere_body(self, geo_name, radius, mat_name, pos, mass, friction=0.35, bounciness=0.10,
                        velocity=None, angular_velocity=None, tag=""):
        if geo_name not in self.geometries:
            self.geometries[geo_name] = {"std": "sphere", "radius": radius, "segments": 32, "rings": 20}
        b = {
            "geometry": geo_name,
            "materials": [mat_name],
            "shape": {"type": "sphere", "radius": radius},
            "translation": [round(v, 5) for v in pos],
            "mass": round(mass, 5),
            "friction": friction,
            "bounciness": bounciness,
        }
        if velocity is not None:
            b["velocity"] = [round(v, 5) for v in velocity]
        if angular_velocity is not None:
            b["angular_velocity"] = [round(v, 5) for v in angular_velocity]
        self.bodies.append(b)
        self.body_tags.append(tag or geo_name)

    def verify_no_overlaps(self):
        """Fast spatial-sort AABB check across all axis-aligned rigid bodies at t=0."""
        items = []
        for i, b in enumerate(self.bodies):
            if "rotation" in b:
                continue
            p = b["translation"]
            sh = b["shape"]
            if sh["type"] == "box":
                hx, hy, hz = sh["size"][0] * 0.5, sh["size"][1] * 0.5, sh["size"][2] * 0.5
            else:
                hx = hy = hz = sh["radius"]
            items.append((p[0] - hx, p[0] + hx, p[1] - hy, p[1] + hy, p[2] - hz, p[2] + hz, i))
        items.sort(key=lambda t: t[0])
        overlaps = 0
        n = len(items)
        for a_idx in range(n):
            ax0, ax1, ay0, ay1, az0, az1, i = items[a_idx]
            for b_idx in range(a_idx + 1, n):
                bx0, bx1, by0, by1, bz0, bz1, j = items[b_idx]
                if bx0 >= ax1 - 1e-6:
                    break
                if ay0 < by1 - 1e-6 and ay1 > by0 + 1e-6 and az0 < bz1 - 1e-6 and az1 > bz0 + 1e-6:
                    overlaps += 1
                    if overlaps <= 12:
                        print(f"OVERLAP: {i} ({self.body_tags[i]}) vs {j} ({self.body_tags[j]}): "
                              f"X[{ax0:.4f},{ax1:.4f}]vs[{bx0:.4f},{bx1:.4f}] "
                              f"Y[{ay0:.4f},{ay1:.4f}]vs[{by0:.4f},{by1:.4f}] "
                              f"Z[{az0:.4f},{az1:.4f}]vs[{bz0:.4f},{bz1:.4f}]")
        print(f"AABB check across {len(self.bodies)} rigid bodies: {overlaps} overlaps.")
        if overlaps > 0:
            raise RuntimeError(f"{overlaps} bodies overlap at the start")

    def build_detailed_building(
        self, prefix, cx, cz, w, d, n_stories, story_h, brick_mat, trim_mat, slab_mat, win_mat,
        base_mass_scale=1.0, roof_mass=0.85, roof_pent_mass=1.10,
        has_water_tank=False, has_fire_escape=False, neon_spec=None, awning_mat=None,
        is_lantern_top=False, ground_friction=0.82, upper_friction=0.58
    ):
        """One building, every part a rigid body:
        - four courses of running-bond bricks per storey, with piers and lintels around the window openings
        - a lit room block behind each window bay (its material goes dark when the block is moved)
        - floor slabs split in two, so floors can crack and pancake; belt-course slabs project as cornices
        - optional roof water tank on legs, fire-escape stack, awning on posts and a neon sign
        Returns the height of the roof.
        """
        y = Y_SIDEWALK + GAP_Y
        wall_t = 0.020  # Slimmer miniature brick thickness
        slab_h = 0.009
        n_courses = 4
        course_h = (story_h - (n_courses - 1) * GAP_Y) / n_courses
        win_h = course_h * 2.0 + GAP_Y

        # Number of bricks along X (front/back) and Z (left/right)
        n_fx = max(5, int(round(w / 0.030)))
        n_sz = max(4, int(round((d - 2 * wall_t - 2 * GAP_H) / 0.028)))

        fb_w = (w - (n_fx - 1) * GAP_H) / n_fx
        side_span = d - 2 * wall_t - 2 * GAP_H
        sb_d = (side_span - (n_sz - 1) * GAP_H) / n_sz

        # Interior recessed window zone (2 mm clear of the perimeter walls)
        inner_w = w - 2 * wall_t - 0.006
        inner_d = d - 2 * wall_t - 0.006
        n_win_bays = 2
        win_w = (inner_w - (n_win_bays - 1) * 0.004) / n_win_bays

        # Precompute awning geometry so neon_spec=("awning", ...) can sit on top of it
        awn_x = (cx - w * 0.24) if has_fire_escape else cx
        awn_w = (w * 0.46) if has_fire_escape else (w * 0.72)
        awn_d = 0.022
        awn_z = cz + d * 0.5 + 0.015  # spans +0.004 .. +0.026 (clears bricks by 4 mm)
        awn_h = 0.010
        awn_top_y = Y_SIDEWALK + story_h - 0.004  # safely below floor 1 slab/cornice
        awn_bot_y = awn_top_y - awn_h

        for fl in range(n_stories):
            fr = ground_friction if fl == 0 else upper_friction
            m_br = 0.010 * base_mass_scale * (1.25 if fl == 0 else 1.0)
            m_sl = 0.085 * base_mass_scale * (1.25 if fl >= n_stories - 2 else 1.0)

            # Floor slab above ground (split into 2 concrete deck panels -> cracks & pancakes)
            # On belt-course floors (fl==1 or fl==n_stories-1), slab projects 6mm proud as a physically supported cornice
            if fl > 0:
                plank_w = (w - GAP_H) * 0.5
                is_belt = (fl == 1 or fl == n_stories - 1)
                sl_d = (d + 0.012) if is_belt else d
                sl_mat = trim_mat if is_belt else slab_mat
                for si, sx in enumerate((-1, 1)):
                    px = cx + sx * (plank_w * 0.5 + GAP_H * 0.5)
                    self.add_box_body(
                        f"{prefix}_slab{'_c' if is_belt else ''}", [plank_w, slab_h, sl_d], sl_mat,
                        [px, y + slab_h * 0.5, cz], mass=m_sl, friction=fr, tag=f"{prefix}_slab_{fl}_{si}"
                    )
                y += slab_h + GAP_Y

            # 4 running-bond brick courses per story:
            # Course 0 = sill (ground front leaves doorway open between corner piers)
            # Courses 1 & 2 = window opening piers on front/back + staggered running-bond side bricks
            # Course 3 = pier-to-pier lintel beams on front/back + staggered side bricks
            pier_indices = [0, n_fx // 2, n_fx - 1]
            for c_idx in range(n_courses):
                yc = y + c_idx * (course_h + GAP_Y) + course_h * 0.5
                # Front & back walls
                for sz_sign in (-1, 1):
                    bz = cz + sz_sign * (d * 0.5 - wall_t * 0.5)
                    if c_idx in (1, 2):
                        for k in pier_indices:
                            bx = cx - w * 0.5 + fb_w * 0.5 + k * (fb_w + GAP_H)
                            self.add_box_body(
                                f"{prefix}_fbrick", [fb_w, course_h, wall_t], brick_mat,
                                [bx, yc, bz], mass=m_br, friction=fr, tag=f"{prefix}_fb_{fl}_{c_idx}_{k}"
                            )
                    elif c_idx == 3:
                        # Two lintel beams, left pier to centre pier and centre pier to right pier
                        lintel_w = (w - GAP_H) * 0.5
                        for li, lx_sign in enumerate((-1, 1)):
                            lx = cx + lx_sign * (lintel_w * 0.5 + GAP_H * 0.5)
                            self.add_box_body(
                                f"{prefix}_lintel", [lintel_w, course_h, wall_t], trim_mat if (fl == 0) else brick_mat,
                                [lx, yc, bz], mass=m_br * 2.2, friction=fr, tag=f"{prefix}_lintel_{fl}_{sz_sign}_{li}"
                            )
                    else:
                        for k in range(n_fx):
                            if fl == 0 and sz_sign == 1 and 0 < k < n_fx - 1:
                                continue
                            bx = cx - w * 0.5 + fb_w * 0.5 + k * (fb_w + GAP_H)
                            self.add_box_body(
                                f"{prefix}_fbrick", [fb_w, course_h, wall_t], brick_mat,
                                [bx, yc, bz], mass=m_br, friction=fr, tag=f"{prefix}_fb_{fl}_{c_idx}_{k}"
                            )
                # Left & right side walls (running bond staggered on odd courses 1 & 3)
                for sx_sign in (-1, 1):
                    bx = cx + sx_sign * (w * 0.5 - wall_t * 0.5)
                    if c_idx % 2 == 1 and n_sz >= 3:
                        half_d = (sb_d - GAP_H) * 0.5
                        z_cursor = cz - side_span * 0.5
                        self.add_box_body(
                            f"{prefix}_shalf", [wall_t, course_h, half_d], brick_mat,
                            [bx, yc, z_cursor + half_d * 0.5], mass=m_br * 0.5, friction=fr, tag=f"{prefix}_sh_{fl}_{c_idx}_a"
                        )
                        z_cursor += half_d + GAP_H
                        for k in range(n_sz - 1):
                            self.add_box_body(
                                f"{prefix}_sbrick", [wall_t, course_h, sb_d], brick_mat,
                                [bx, yc, z_cursor + sb_d * 0.5], mass=m_br, friction=fr, tag=f"{prefix}_sb_{fl}_{c_idx}_{k}"
                            )
                            z_cursor += sb_d + GAP_H
                        self.add_box_body(
                            f"{prefix}_shalf", [wall_t, course_h, half_d], brick_mat,
                            [bx, yc, z_cursor + half_d * 0.5], mass=m_br * 0.5, friction=fr, tag=f"{prefix}_sh_{fl}_{c_idx}_b"
                        )
                    else:
                        for k in range(n_sz):
                            bz = cz - side_span * 0.5 + sb_d * 0.5 + k * (sb_d + GAP_H)
                            self.add_box_body(
                                f"{prefix}_sbrick", [wall_t, course_h, sb_d], brick_mat,
                                [bx, yc, bz], mass=m_br, friction=fr, tag=f"{prefix}_sb_{fl}_{c_idx}_{k}"
                            )

            # Recessed interior lit room-window blocks (distinct ground vs upper material -> 1-to-1 pieces nodes)
            win_y_base = y if fl == 0 else (y + course_h + GAP_Y)
            actual_wh = (course_h * 3.0 + 2 * GAP_Y) if fl == 0 else win_h
            w_sfx = "g" if fl == 0 else "u"
            for wb in range(n_win_bays):
                wx = cx - inner_w * 0.5 + win_w * 0.5 + wb * (win_w + 0.004)
                self.add_box_body(
                    f"{prefix}_win_{w_sfx}", [win_w, actual_wh, inner_d], f"{win_mat}_{w_sfx}",
                    [wx, win_y_base + actual_wh * 0.5, cz],
                    mass=0.032 * base_mass_scale, friction=fr, tag=f"{prefix}_win_{fl}_{wb}"
                )

            # Storefront awning on two posts
            if fl == 0 and awning_mat is not None:
                post_h = awn_bot_y - (Y_SIDEWALK + GAP_Y) - GAP_Y
                for sx in (-1, 1):
                    px = awn_x + sx * (awn_w * 0.42)
                    self.add_box_body(
                        f"{prefix}_awn_post", [0.005, post_h, 0.012], "mat_iron_dark",
                        [px, Y_SIDEWALK + GAP_Y + post_h * 0.5, awn_z],
                        mass=0.012, friction=0.78, tag=f"{prefix}_awn_post_{sx}"
                    )
                self.add_box_body(
                    f"{prefix}_awning", [awn_w, awn_h, awn_d], awning_mat,
                    [awn_x, awn_bot_y + awn_h * 0.5, awn_z],
                    mass=0.024, friction=0.72, tag=f"{prefix}_awning"
                )

            y += story_h + GAP_Y

        # Fire-escape stack on the front right, each deck on four corner struts so it stands until struck
        if has_fire_escape:
            fe_w = w * 0.40
            fe_x = cx + w * 0.25
            fe_d = 0.020
            fe_z = cz + d * 0.5 + 0.012 + fe_d * 0.5  # spans +0.012 .. +0.032 (6 mm clear of belt-course slabs)
            fe_y = Y_SIDEWALK + GAP_Y
            for fl in range(min(4, n_stories)):
                seg_h = story_h + (slab_h if fl > 0 else 0.0)
                if fl > 0:
                    self.add_box_body(
                        f"{prefix}_fe_deck", [fe_w, 0.006, fe_d], "mat_iron_dark",
                        [fe_x, fe_y + 0.003, fe_z], mass=0.016, friction=0.72, tag=f"{prefix}_fe_deck_{fl}"
                    )
                    # Front and rear railing bars, symmetric so the deck stays balanced
                    for rz_s in (-1, 1):
                        self.add_box_body(
                            f"{prefix}_fe_rail", [fe_w * 0.72, 0.012, 0.0035], "mat_iron_dark",
                            [fe_x, fe_y + 0.006 + GAP_Y + 0.006, fe_z + rz_s * (fe_d * 0.5 - 0.002)],
                            mass=0.005, friction=0.72, tag=f"{prefix}_fe_rail_{fl}_{rz_s}"
                        )
                    fe_y += 0.006 + GAP_Y
                strut_h = seg_h - (0.006 + GAP_Y if fl > 0 else 0.0) - GAP_Y
                if strut_h > 0.01:
                    for sx in (-1, 1):
                        for sz in (-1, 1):
                            self.add_box_body(
                                f"{prefix}_fe_strut", [0.005, strut_h, 0.005], "mat_iron_dark",
                                [fe_x + sx * (fe_w * 0.44), fe_y + strut_h * 0.5, fe_z + sz * (fe_d * 0.34)],
                                mass=0.006, friction=0.74, tag=f"{prefix}_fe_strut_{fl}_{sx}_{sz}"
                            )
                    fe_y += strut_h + GAP_Y

        # Roof concrete slab (projects 6 mm proud as a proper crowning cornice)
        self.add_box_body(
            f"{prefix}_roof", [w, slab_h * 1.3, d + 0.012], slab_mat,
            [cx, y + slab_h * 0.65, cz], mass=roof_mass, friction=upper_friction, tag=f"{prefix}_roof"
        )
        y += slab_h * 1.3 + GAP_Y
        parapet_top_y = y

        if is_lantern_top:
            # Building 4: a lit lantern block, a stepped cap and a spire
            lan_w, lan_h = w * 0.78, 0.068
            self.add_box_body(
                f"{prefix}_lantern", [lan_w, lan_h, d * 0.78], f"mat_{prefix}_lantern",
                [cx, y + lan_h * 0.5, cz], mass=roof_pent_mass, friction=upper_friction, tag=f"{prefix}_lantern"
            )
            y += lan_h + GAP_Y
            self.add_box_body(
                f"{prefix}_cap1", [w * 0.88, 0.016, d * 0.88], trim_mat,
                [cx, y + 0.008, cz], mass=0.14, friction=upper_friction, tag=f"{prefix}_cap1"
            )
            y += 0.016 + GAP_Y
            self.add_box_body(
                f"{prefix}_cap2", [w * 0.52, 0.022, d * 0.52], trim_mat,
                [cx, y + 0.011, cz], mass=0.09, friction=upper_friction, tag=f"{prefix}_cap2"
            )
            y += 0.022 + GAP_Y
            self.add_box_body(
                f"{prefix}_spire", [0.010, 0.048, 0.010], "mat_iron_dark",
                [cx, y + 0.024, cz], mass=0.02, friction=upper_friction, tag=f"{prefix}_spire"
            )
        else:
            # Roof parapet coping bricks along front & back edges 
            n_p = 4
            pw = (w - (n_p - 1) * GAP_H) / n_p
            ph = 0.018
            for sz_sign in (-1, 1):
                bz = cz + sz_sign * (d * 0.5 - 0.010)
                for k in range(n_p):
                    bx = cx - w * 0.5 + pw * 0.5 + k * (pw + GAP_H)
                    self.add_box_body(
                        f"{prefix}_parapet", [pw, ph, 0.016], trim_mat,
                        [bx, y + ph * 0.5, bz], mass=0.015 * base_mass_scale, friction=upper_friction,
                        tag=f"{prefix}_parapet_{sz_sign}_{k}"
                    )
            parapet_top_y = y + ph

            # Rooftop mechanical penthouse on right half (clear of the water tank and parapets)
            pent_w, pent_h, pent_d = w * 0.36, 0.042, d * 0.42
            pent_x, pent_z = cx + w * 0.22, cz - 0.003
            self.add_box_body(
                f"{prefix}_pent", [pent_w, pent_h, pent_d], trim_mat,
                [pent_x, y + pent_h * 0.5, pent_z],
                mass=roof_pent_mass, friction=upper_friction, tag=f"{prefix}_pent"
            )
            # Optional rooftop wooden-stave water tower on left half (4 iron legs + barrel + cap)
            if has_water_tank:
                tx, tz = cx - w * 0.24, cz + 0.002
                leg_h = 0.022
                for lx in (-0.012, 0.012):
                    for lz in (-0.012, 0.012):
                        self.add_box_body(
                            f"{prefix}_wt_leg", [0.0055, leg_h, 0.0055], "mat_iron_dark",
                            [tx + lx, y + leg_h * 0.5, tz + lz], mass=0.008, friction=0.68, tag=f"{prefix}_wt_leg"
                        )
                ty = y + leg_h + GAP_Y
                self.add_box_body(
                    f"{prefix}_wt_tank", [0.036, 0.038, 0.036], "mat_wood_tank",
                    [tx, ty + 0.019, tz], mass=0.14, friction=0.65, tag=f"{prefix}_wt_tank", radius=0.009
                )
                self.add_box_body(
                    f"{prefix}_wt_cap", [0.040, 0.010, 0.040], "mat_iron_dark",
                    [tx, ty + 0.038 + GAP_Y + 0.005, tz], mass=0.035, friction=0.65, tag=f"{prefix}_wt_cap", radius=0.003
                )
            else:
                self.add_box_body(
                    f"{prefix}_hvac", [0.034, 0.018, 0.028], "mat_steel_ramp",
                    [cx - w * 0.24, y + 0.009, cz + 0.004], mass=0.06, friction=0.62, tag=f"{prefix}_hvac"
                )
                self.add_box_body(
                    f"{prefix}_ant", [0.006, 0.065, 0.006], "mat_iron_dark",
                    [pent_x, y + pent_h + GAP_Y + 0.0325, pent_z], mass=0.015, friction=0.62, tag=f"{prefix}_ant"
                )

        # Breakable glowing coloured NEON SIGN (3 physically supported placement modes)
        if neon_spec is not None:
            mode, n_mat, n_size, n_mass = neon_spec
            nw, nh, nd = n_size
            if mode == "awning":
                # Centered directly over awning's supported Z centerline (clears projecting belt-course at +0.006)
                nz = awn_z
                ny = awn_top_y + GAP_Y + nh * 0.5
                self.add_box_body(
                    f"{prefix}_neon", n_size, n_mat, [awn_x, ny, nz],
                    mass=n_mass, friction=0.72, tag=f"{prefix}_neon"
                )
            elif mode == "roof_front":
                # Sits directly on top of the front rooftop parapet coping
                nz = cz + d * 0.5 - 0.010
                ny = parapet_top_y + GAP_Y + nh * 0.5
                self.add_box_body(
                    f"{prefix}_neon", n_size, n_mat, [cx, ny, nz],
                    mass=n_mass, friction=0.65, tag=f"{prefix}_neon"
                )
            elif mode == "sidewalk_right":
                # Tall vertical blade neon sign standing on a steel pedestal just outside front-right corner
                nx = cx + w * 0.5 + nw * 0.5 + 0.008
                nz = cz + d * 0.5 - 0.012
                plinth_h = 0.095
                self.add_box_body(
                    f"{prefix}_neon_plinth", [nw * 0.9, plinth_h, nd * 0.9], "mat_iron_dark",
                    [nx, Y_SIDEWALK + GAP_Y + plinth_h * 0.5, nz],
                    mass=0.06, friction=0.75, tag=f"{prefix}_neon_plinth"
                )
                self.add_box_body(
                    f"{prefix}_neon", n_size, n_mat,
                    [nx, Y_SIDEWALK + GAP_Y + plinth_h + GAP_Y + nh * 0.5, nz],
                    mass=n_mass, friction=0.70, tag=f"{prefix}_neon"
                )

        return y

    def build_crane(self):
        """The tower crane at X=-0.34, Z=-0.35: base, one-piece mast, ladder, cab, a jib balanced by three
        counterweight slabs, trolley and beacon."""
        cx, cz = -0.34, -0.35
        y = Y_SIDEWALK + GAP_Y

        bh = 0.028
        self.add_box_body("crane_base", [0.105, bh, 0.105], "mat_concrete_dark",
                          [cx, y + bh * 0.5, cz], mass=3.80, friction=0.92, tag="crane_base")
        y += bh + GAP_Y

        # Central rigid yellow steel truss spine (pivots intact so crane reliably hammers Building 2)
        mh = 0.390
        self.add_box_body("crane_mast_spine", [0.048, mh, 0.048], "mat_crane_yellow",
                          [cx, y + mh * 0.5, cz], mass=1.80, friction=0.84, tag="crane_mast_spine")
        # A ladder of six stacked segments in front of the mast, resting on the base at Z = cz + 0.029
        ly = y
        for k in range(6):
            lh = (mh - 5 * GAP_Y) / 6.0
            self.add_box_body("crane_ladder", [0.024, lh, 0.008], "mat_iron_dark",
                              [cx, ly + lh * 0.5, cz + 0.029], mass=0.018, friction=0.65, tag=f"crane_ladder_{k}")
            ly += lh + GAP_Y

        y += mh + GAP_Y

        # Glazed yellow operator cab (warm interior glow -> blacks out on fall)
        ch = 0.040
        self.add_box_body("crane_cab", [0.060, ch, 0.060], "mat_crane_cab",
                          [cx, y + ch * 0.5, cz], mass=0.28, friction=0.78, tag="crane_cab")
        y += ch + GAP_Y

        # Long yellow crane jib beam: length 0.46 m, centered at cx + 0.072 = -0.268 -> spans X = -0.498 .. -0.038
        # B2 left wall is at X = +0.0025 (X=+0.085, W=0.165) -> 4.0 cm clean air gap
        # Exact static torque balance around cx = -0.34:
        #   jib:     2.80 kg * (+0.072) = +0.2016
        #   trolley: 1.15 kg * (+0.220) = +0.2530 (at X = -0.120)
        #   sum right = +0.4546
        #   3 stacked counterweight slabs at cx - 0.145 (-0.485): total mass = 0.4546 / 0.145 = 3.1352 kg
        jh = 0.032
        jib_cx = cx + 0.072
        self.add_box_body("crane_jib", [0.46, jh, 0.036], "mat_crane_yellow",
                          [jib_cx, y + jh * 0.5, cz], mass=2.80, friction=0.78, bounciness=0.04, tag="crane_jib")
        y += jh + GAP_Y

        # 3 stacked concrete counterweight slabs (break apart & scatter when crane tips)
        cw_each = 3.1352 / 3.0
        cw_h = 0.019
        cwy = y
        for k in range(3):
            self.add_box_body("crane_cw_slab", [0.064, cw_h, 0.056], "mat_concrete_dark",
                              [cx - 0.145, cwy + cw_h * 0.5, cz], mass=cw_each, friction=0.72, tag=f"crane_cw_{k}")
            cwy += cw_h + GAP_Y

        # Heavy iron trolley + hoist housing near right tip
        th = 0.042
        self.add_box_body("crane_trolley", [0.054, th, 0.048], "mat_iron_dark",
                          [cx + 0.220, y + th * 0.5, cz], mass=1.15, friction=0.76, tag="crane_trolley")

        # Glowing crimson aviation beacon perched on mast centerline
        self.add_box_body("crane_beacon", [0.022, 0.026, 0.022], "mat_red_beacon",
                          [cx, y + 0.013, cz], mass=0.04, friction=0.70, tag="crane_beacon")

    def build_parked_cars_and_street_props(self):
        """Three parked model cars in the north gutter and street furniture on the north kerb
        (hydrants, a mailbox, bins, barricades), all rigid bodies the rubble can hit."""
        # 3 parked cars hugged right up against the north curb (Z = -0.132, 7 mm from curb -> all 3 get struck by rubble)
        cars = [
            ("car_blue",  -0.54, -0.132, "mat_car_blue",  "mat_car_cabin"),
            ("car_taxi",   0.18, -0.132, "mat_car_taxi",  "mat_car_cabin"),
            ("car_green",  0.66, -0.128, "mat_car_green", "mat_car_cabin"),
        ]
        for cname, cx, cz, body_mat, cab_mat in cars:
            # Lower chassis (bevelled model-car body sitting on asphalt Y=0)
            y = GAP_Y
            self.add_box_body(
                "model_car_body", [0.094, 0.019, 0.042], body_mat,
                [cx, y + 0.0095, cz], mass=0.14, friction=0.45, bounciness=0.06, tag=f"{cname}_body", radius=0.004
            )
            # Upper glazed cabin roof
            y += 0.019 + GAP_Y
            self.add_box_body(
                "model_car_cab", [0.048, 0.014, 0.036], cab_mat,
                [cx - 0.004, y + 0.007, cz], mass=0.05, friction=0.55, tag=f"{cname}_cab", radius=0.003
            )
            # A red taillight block resting on the rear deck
            self.add_box_body(
                "model_car_tail", [0.006, 0.006, 0.034], "mat_red_beacon",
                [cx - 0.040, 0.019 + 2 * GAP_Y + 0.003, cz], mass=0.008, friction=0.60, tag=f"{cname}_tail", radius=0.001
            )

        # Rigid street furniture along north curb (Y = Y_SIDEWALK) that gets slammed by collapsing facades
        # 1. Red fire hydrants (X = -0.39, Z = -0.185)
        self.add_box_body("hydrant_body", [0.014, 0.028, 0.014], "mat_hydrant_red",
                          [-0.39, Y_SIDEWALK + GAP_Y + 0.014, -0.185], mass=0.035, friction=0.55, tag="hydrant_1", radius=0.003)
        self.add_box_body("hydrant_body", [0.014, 0.028, 0.014], "mat_hydrant_red",
                          [0.57, Y_SIDEWALK + GAP_Y + 0.014, -0.185], mass=0.035, friction=0.55, tag="hydrant_2", radius=0.003)

        # 2. Blue mailbox (X = +0.29, Z = -0.19)
        self.add_box_body("mailbox_box", [0.020, 0.034, 0.020], "mat_mailbox_blue",
                          [0.29, Y_SIDEWALK + GAP_Y + 0.017, -0.19], mass=0.045, friction=0.55, tag="mailbox_1", radius=0.003)

        # 3. Steel bins
        for idx, (tx, tz) in enumerate(((-0.44, -0.19), (-0.06, -0.19), (0.33, -0.19), (0.79, -0.185))):
            self.add_box_body("trash_bin", [0.018, 0.026, 0.018], "mat_steel_ramp",
                              [tx, Y_SIDEWALK + GAP_Y + 0.013, tz], mass=0.025, friction=0.50, tag=f"trash_bin_{idx}", radius=0.003)

        # 4. Rigid-body yellow demolition sawhorses on the north curb edge (X = -0.18 and X = +0.50)
        for idx, bx in enumerate((-0.18, 0.50)):
            self.add_box_body("curb_barricade", [0.078, 0.030, 0.014], "mat_crane_yellow",
                              [bx, Y_SIDEWALK + GAP_Y + 0.015, -0.185], mass=0.045, friction=0.52, tag=f"curb_barricade_{idx}")

    def build_ramp_and_ball(self):
        """The steel ramp, a static collider tilted 18 degrees, and the 9.5 kg cast-iron ball that rolls down it."""
        cz = -0.365
        pitch = math.radians(-18.0)
        q_ramp = quat_from_axis_angle((0.0, 0.0, 1.0), pitch)
        tx, ty = math.cos(pitch), math.sin(pitch)
        nx, ny = -math.sin(pitch), math.cos(pitch)

        # Exit lip at X = -0.78, Y = 0.22 -> the ball meets building 1 at its third and fourth floors
        ramp_c = (-1.15, 0.330, cz)

        self.static_nodes.append({
            "type": "mesh", "name": "ramp_deck",
            "geometry": {"std": "rounded_box", "size": [0.76, 0.018, 0.125], "radius": 0.0025, "segments": 4},
            "materials": ["mat_steel_ramp"],
            "translation": list(ramp_c),
            "rotation": q_ramp,
        })
        self.colliders.append({
            "node": "ramp_deck",
            "shape": {"type": "box", "size": [0.76, 0.018, 0.125]},
            "friction": 0.30, "bounciness": 0.05,
        })

        for name, side in (("ramp_flange_n", -1), ("ramp_flange_s", 1)):
            fl_pos = [ramp_c[0] + nx * 0.016, ramp_c[1] + ny * 0.016, cz + side * 0.066]
            self.static_nodes.append({
                "type": "mesh", "name": name,
                "geometry": {"std": "rounded_box", "size": [0.76, 0.022, 0.008], "radius": 0.002, "segments": 4},
                "materials": ["mat_iron_dark"],
                "translation": fl_pos,
                "rotation": q_ramp,
            })

        for idx, s_along in enumerate((-0.32, 0.22)):
            px = ramp_c[0] + s_along * tx - 0.010 * nx
            py = ramp_c[1] + s_along * ty - 0.010 * ny
            leg_h = max(0.02, py - Y_SIDEWALK)
            for side in (-0.050, 0.050):
                self.static_nodes.append({
                    "type": "mesh", "name": f"ramp_leg_{idx}_{'n' if side < 0 else 's'}",
                    "geometry": {"std": "rounded_box", "size": [0.014, leg_h, 0.014], "radius": 0.002, "segments": 4},
                    "materials": ["mat_iron_dark"],
                    "translation": [px, Y_SIDEWALK + leg_h * 0.5, cz + side],
                })

        # The 9.5 kg ball starts at the top of the ramp, rolling at 0.24 m/s
        r_ball = 0.054
        s_start = -0.33
        n_off = 0.009 + r_ball + 0.0015
        ball_pos = [
            ramp_c[0] + s_start * tx + n_off * nx,
            ramp_c[1] + s_start * ty + n_off * ny,
            cz,
        ]
        v0 = 0.24
        self.add_sphere_body(
            "wreck_ball", r_ball, "mat_cast_iron_ball", ball_pos,
            mass=9.5, friction=0.35, bounciness=0.08,
            velocity=[v0 * tx, v0 * ty, 0.0],
            angular_velocity=[0.0, 0.0, -v0 / r_ball],
            tag="wreck_ball"
        )

    def add_streetlamp(self, name, x, z, arm_dir_z=-1.0, pole_h=0.26, energy=2.8, cool=False):
        """A gooseneck streetlamp, static: cool mercury-vapour (5800 K) or warm sodium (2550 K)."""
        self.static_nodes.append({
            "type": "mesh", "name": f"{name}_base",
            "geometry": {"std": "rounded_box", "size": [0.022, 0.024, 0.022], "radius": 0.003, "segments": 4},
            "materials": ["mat_iron_dark"],
            "translation": [x, Y_SIDEWALK + 0.012, z],
        })
        self.static_nodes.append({
            "type": "mesh", "name": f"{name}_pole",
            "geometry": {"std": "cylinder", "radius": 0.0040, "height": pole_h, "segments": 16},
            "materials": ["mat_iron_dark"],
            "translation": [x, Y_SIDEWALK + 0.024 + pole_h * 0.5, z],
        })
        arm_len = 0.075
        arm_y = Y_SIDEWALK + 0.024 + pole_h
        arm_z = z + arm_dir_z * (arm_len * 0.5)
        self.static_nodes.append({
            "type": "mesh", "name": f"{name}_arm",
            "geometry": {"std": "rounded_box", "size": [0.006, 0.006, arm_len], "radius": 0.002, "segments": 4},
            "materials": ["mat_iron_dark"],
            "translation": [x, arm_y, arm_z],
        })
        head_z = z + arm_dir_z * (arm_len - 0.008)
        self.static_nodes.append({
            "type": "mesh", "name": f"{name}_hood",
            "geometry": {"std": "cone", "radius": 0.019, "height": 0.014, "segments": 20},
            "materials": ["mat_iron_dark"],
            "translation": [x, arm_y - 0.004, head_z],
        })
        self.static_nodes.append({
            "type": "mesh", "name": f"{name}_bulb",
            "geometry": {"std": "sphere", "radius": 0.0085, "segments": 16, "rings": 12},
            "materials": ["mat_mercury_bulb" if cool else "mat_sodium_bulb"],
            "translation": [x, arm_y - 0.014, head_z],
        })
        self.lights.append({
            "type": "light", "name": f"{name}_spot",
            "shape": "spot",
            "translation": [x, arm_y - 0.024, head_z],
            "target": [x, 0.06, -0.22 if arm_dir_z < 0 else 0.10],
            "energy": energy,
            "color": [0.72, 0.88, 1.0] if cool else [1.0, 0.72, 0.36],
            "temperature": 5800 if cool else 2550,
            "radius": 0.015,
            "spot_size": 2.10,
            "spot_blend": 0.62,
        })

    def build_stage_and_props(self):
        self.static_nodes.append({
            "type": "mesh", "name": "street_bed",
            "geometry": {"std": "box", "size": [5.2, 0.20, 3.4]},
            "materials": ["mat_wet_street"],
            "translation": [0.0, -0.10, 0.0],
        })
        self.colliders.append({
            "node": "street_bed",
            "shape": {"type": "box", "size": [5.2, 0.20, 3.4]},
            "friction": 0.56, "bounciness": 0.04,
        })

        self.static_nodes.append({
            "type": "mesh", "name": "north_sidewalk",
            "geometry": {"std": "rounded_box", "size": [4.2, Y_SIDEWALK, 0.64], "radius": 0.003, "segments": 4},
            "materials": ["mat_sidewalk"],
            "translation": [0.0, Y_SIDEWALK * 0.5, -0.48],
        })
        self.colliders.append({
            "node": "north_sidewalk",
            "shape": {"type": "box", "size": [4.2, Y_SIDEWALK, 0.64]},
            "friction": 0.74, "bounciness": 0.04,
        })

        self.static_nodes.append({
            "type": "mesh", "name": "south_sidewalk",
            "geometry": {"std": "rounded_box", "size": [4.2, Y_SIDEWALK, 0.54], "radius": 0.003, "segments": 4},
            "materials": ["mat_sidewalk"],
            "translation": [0.0, Y_SIDEWALK * 0.5, 0.85],
        })
        self.colliders.append({
            "node": "south_sidewalk",
            "shape": {"type": "box", "size": [4.2, Y_SIDEWALK, 0.54]},
            "friction": 0.62, "bounciness": 0.04,
        })

        # Streetlamps, alternating cool mercury vapour and warm sodium
        self.add_streetlamp("lamp_s1", x=-0.96, z=0.61, arm_dir_z=-1.0, pole_h=0.26, energy=2.8, cool=False)
        self.add_streetlamp("lamp_s2", x=-0.18, z=0.61, arm_dir_z=-1.0, pole_h=0.26, energy=3.0, cool=True)
        self.add_streetlamp("lamp_s3", x=0.46,  z=0.61, arm_dir_z=-1.0, pole_h=0.26, energy=2.8, cool=False)
        self.add_streetlamp("lamp_s4", x=1.08,  z=0.61, arm_dir_z=-1.0, pole_h=0.26, energy=2.6, cool=True)
        self.add_streetlamp("lamp_n1", x=-0.96, z=-0.19, arm_dir_z=1.0, pole_h=0.25, energy=2.4, cool=True)
        # No second north lamp: one at x=+1.02 stood in the path of building 4's fall without being a body.

        # Two foreground curb storm drain grates (flush on wet asphalt gutter)
        for idx, gx in enumerate((-0.72, 0.34)):
            self.static_nodes.append({
                "type": "mesh", "name": f"drain_grate_{idx}",
                "geometry": {"std": "rounded_box", "size": [0.055, 0.003, 0.032], "radius": 0.001, "segments": 2},
                "materials": ["mat_iron_dark"],
                "translation": [gx, 0.001, -0.140],
            })

        # Background skyline: boxes in two depth layers with stepped crowns (look.py pushes them further back)
        skyline_layers = [
            # Mid-back skyline plane (Z ~ -1.85)
            (-1.68, 0.38, -1.82, 0.36, 0.76, 0.24),
            (-1.26, 0.48, -1.90, 0.34, 0.96, 0.26),
            (-1.26, 1.02, -1.90, 0.20, 0.16, 0.18),  # stepped crown
            (-0.82, 0.34, -1.85, 0.38, 0.68, 0.24),
            (-0.40, 0.56, -1.96, 0.36, 1.12, 0.26),
            (-0.40, 1.18, -1.96, 0.22, 0.18, 0.18),  # Art Deco setback
            ( 0.04, 0.42, -1.88, 0.38, 0.84, 0.24),
            ( 0.48, 0.60, -2.02, 0.38, 1.20, 0.26),
            ( 0.48, 1.26, -2.02, 0.22, 0.16, 0.18),
            ( 0.96, 0.44, -1.90, 0.38, 0.88, 0.24),
            ( 1.44, 0.52, -1.84, 0.40, 1.04, 0.26),
            # Deep far skyline plane (Z ~ -2.45)
            (-1.02, 0.62, -2.45, 0.44, 1.24, 0.28),
            (-0.14, 0.72, -2.52, 0.48, 1.44, 0.28),
            ( 0.74, 0.66, -2.48, 0.46, 1.32, 0.28),
            ( 1.66, 0.58, -2.42, 0.42, 1.16, 0.28),
        ]
        for idx, (sx, sy, sz, sw, sh, sd) in enumerate(skyline_layers):
            self.static_nodes.append({
                "type": "mesh", "name": f"bg_bldg_{idx}",
                "geometry": {"std": "rounded_box", "size": [sw, sh, sd], "radius": 0.005, "segments": 2},
                "materials": ["mat_bg_building"],
                "translation": [sx, sy, sz],
            })

        # Blue moonlight rim key
        self.lights.append({
            "type": "light", "name": "moon_rim",
            "shape": "sun",
            "rotation": quat_from_lookat([0.0, 0.0, 0.0], [-0.38, -0.48, 0.78]),
            "energy": 0.58,
            "color": [0.42, 0.68, 1.0],
            "angle": 0.06,
        })

        # Subtle cool-blue sky fill from high street side + balanced cool/neutral practical fill
        self.lights.extend([
            {
                "type": "light", "name": "moon_sky_fill",
                "shape": "rectangle",
                "translation": [-0.10, 1.05, 0.95],
                "target": [0.05, 0.16, -0.32],
                "energy": 1.45,
                "color": [0.36, 0.62, 1.0],
                "size": 1.6, "size_y": 0.6,
                "visible_camera": False, "visible_glossy": False,
            },
            # Subtle cool-cyan bounce from Building 2's neon sign onto wet street & neighboring facades
            {
                "type": "light", "name": "neon_cyan_fill",
                "shape": "rectangle",
                "translation": [0.16, 0.26, -0.18],
                "target": [0.08, 0.05, 0.25],
                "energy": 0.65,
                "color": [0.08, 0.90, 1.0],
                "size": 0.06, "size_y": 0.14,
                "spread": 2.4,
                "visible_camera": False,
            },
            # Subtle magenta bounce from Building 1's neon marquee
            {
                "type": "light", "name": "neon_magenta_fill",
                "shape": "rectangle",
                "translation": [-0.58, 0.14, -0.20],
                "target": [-0.54, 0.02, 0.20],
                "energy": 0.50,
                "color": [1.0, 0.14, 0.58],
                "size": 0.12, "size_y": 0.04,
                "spread": 2.4,
                "visible_camera": False,
            },
            # Subtle emerald bounce from Building 4's corner storefront neon
            {
                "type": "light", "name": "neon_emerald_fill",
                "shape": "rectangle",
                "translation": [0.68, 0.10, -0.14],
                "target": [0.66, 0.01, 0.25],
                "energy": 0.45,
                "color": [0.10, 1.0, 0.46],
                "size": 0.09, "size_y": 0.03,
                "spread": 2.4,
                "visible_camera": False,
            },
            {
                "type": "light", "name": "night_env",
                "shape": "environment",
                "color": [0.010, 0.019, 0.042],
                "energy": 1.0,
            },
        ])

        # Height fog in a closed box around the set. As a world medium, vork refuses the near-horizontal
        # rays of the last shot ("world fog optical depth cannot be certified over this ray distance").
        self.static_nodes.append({
            "type": "mesh", "name": "fog_carrier",
            "geometry": {"std": "box", "size": [5.6, 1.65, 4.8]},
            "materials": ["mat_fog_carrier"],
            "translation": [0.0, 0.80, -0.55],
            "visible_shadow": False,
        })

    def build_materials(self):
        self.materials = {
            "mat_wet_street": {
                "program": "wet_street",
                "inputs": {
                    "diff_tex": {"image": "asphalt_d"},
                    "rough_tex": {"image": "asphalt_r"},
                    "norm_tex": {"image": "asphalt_n"},
                    "tile_scale": 2.35,
                    "puddle_level": 0.50,
                    "road_z_min": -0.16,
                    "road_z_max": 0.58,
                },
            },
            "mat_sidewalk": {
                "program": "masonry_metal",
                "inputs": {
                    "diff_tex": {"image": "concrete_d"},
                    "rough_tex": {"image": "concrete_r"},
                    "norm_tex": {"image": "concrete_n"},
                    "base_tint": [0.36, 0.38, 0.42],
                    "rough_scale": 0.55, "rough_bias": 0.12,
                    "coat_weight": 0.42, "coat_roughness": 0.13,
                    "tex_scale": 2.6, "normal_strength": 0.65, "variation": 0.05,
                },
            },
            # Distinct architectural palettes: Crimson Brick, Grey Concrete, Cream Stucco, Slate-Blue Masonry
            "mat_brick_red": {
                "program": "masonry_metal",
                "inputs": {
                    "diff_tex": {"image": "plaster_d"},
                    "rough_tex": {"image": "plaster_r"},
                    "norm_tex": {"image": "plaster_n"},
                    "base_tint": [0.46, 0.12, 0.09],
                    "rough_scale": 0.78, "rough_bias": 0.16,
                    "coat_weight": 0.14, "coat_roughness": 0.26,
                    "tex_scale": 10.0, "normal_strength": 0.75, "variation": 0.26, "seed_offset": 1.0,
                },
            },
            "mat_concrete_grey": {
                "program": "masonry_metal",
                "inputs": {
                    "diff_tex": {"image": "concrete_d"},
                    "rough_tex": {"image": "concrete_r"},
                    "norm_tex": {"image": "concrete_n"},
                    "base_tint": [0.44, 0.47, 0.52],
                    "rough_scale": 0.68, "rough_bias": 0.14,
                    "coat_weight": 0.20, "coat_roughness": 0.22,
                    "tex_scale": 7.5, "normal_strength": 0.60, "variation": 0.16, "seed_offset": 2.0,
                },
            },
            "mat_cream_stucco": {
                "program": "masonry_metal",
                "inputs": {
                    "diff_tex": {"image": "plaster_d"},
                    "rough_tex": {"image": "plaster_r"},
                    "norm_tex": {"image": "plaster_n"},
                    "base_tint": [0.68, 0.63, 0.53],
                    "rough_scale": 0.76, "rough_bias": 0.15,
                    "coat_weight": 0.12, "coat_roughness": 0.28,
                    "tex_scale": 9.0, "normal_strength": 0.65, "variation": 0.16, "seed_offset": 3.0,
                },
            },
            "mat_slate_blue": {
                "program": "masonry_metal",
                "inputs": {
                    "diff_tex": {"image": "plaster_d"},
                    "rough_tex": {"image": "plaster_r"},
                    "norm_tex": {"image": "plaster_n"},
                    "base_tint": [0.22, 0.27, 0.36],
                    "rough_scale": 0.74, "rough_bias": 0.15,
                    "coat_weight": 0.22, "coat_roughness": 0.22,
                    "tex_scale": 9.0, "normal_strength": 0.70, "variation": 0.20, "seed_offset": 4.0,
                },
            },
            "mat_concrete_slab": {
                "program": "masonry_metal",
                "inputs": {
                    "diff_tex": {"image": "concrete_d"},
                    "rough_tex": {"image": "concrete_r"},
                    "norm_tex": {"image": "concrete_n"},
                    "base_tint": [0.34, 0.36, 0.40],
                    "rough_scale": 0.76, "rough_bias": 0.16,
                    "coat_weight": 0.16, "coat_roughness": 0.24,
                    "tex_scale": 6.0, "normal_strength": 0.62, "variation": 0.14, "seed_offset": 5.0,
                },
            },
            "mat_concrete_dark": {
                "program": "masonry_metal",
                "inputs": {
                    "diff_tex": {"image": "concrete_d"},
                    "rough_tex": {"image": "concrete_r"},
                    "norm_tex": {"image": "concrete_n"},
                    "base_tint": [0.18, 0.20, 0.24],
                    "rough_scale": 0.78, "rough_bias": 0.16,
                    "coat_weight": 0.18, "coat_roughness": 0.24,
                    "tex_scale": 6.0, "normal_strength": 0.65, "variation": 0.12, "seed_offset": 6.0,
                },
            },
            "mat_wood_tank": {
                "program": "masonry_metal",
                "inputs": {
                    "diff_tex": {"image": "rust_d"},
                    "rough_tex": {"image": "rust_r"},
                    "norm_tex": {"image": "rust_n"},
                    "base_tint": [0.34, 0.22, 0.13],
                    "metalness": 0.05,
                    "rough_scale": 0.80, "rough_bias": 0.16,
                    "coat_weight": 0.14, "coat_roughness": 0.28,
                    "tex_scale": 9.0, "normal_strength": 0.80, "variation": 0.12, "seed_offset": 7.0,
                },
            },
            "mat_crane_yellow": {
                "program": "masonry_metal",
                "inputs": {
                    "diff_tex": {"image": "metal_d"},
                    "rough_tex": {"image": "metal_r"},
                    "norm_tex": {"image": "metal_n"},
                    "base_tint": [0.92, 0.66, 0.04],
                    "metalness": 0.25,
                    "rough_scale": 0.45, "rough_bias": 0.14,
                    "coat_weight": 0.55, "coat_roughness": 0.16,
                    "tex_scale": 6.5, "normal_strength": 0.55, "variation": 0.08, "seed_offset": 8.0,
                },
            },
            "mat_steel_ramp": {
                "program": "masonry_metal",
                "inputs": {
                    "diff_tex": {"image": "metal_d"},
                    "rough_tex": {"image": "metal_r"},
                    "norm_tex": {"image": "metal_n"},
                    "base_tint": [0.28, 0.32, 0.38],
                    "metalness": 0.82,
                    "rough_scale": 0.50, "rough_bias": 0.16,
                    "coat_weight": 0.25, "coat_roughness": 0.16,
                    "tex_scale": 4.5, "normal_strength": 0.65, "variation": 0.05, "seed_offset": 9.0,
                },
            },
            "mat_iron_dark": {
                "program": "masonry_metal",
                "inputs": {
                    "diff_tex": {"image": "rust_d"},
                    "rough_tex": {"image": "rust_r"},
                    "norm_tex": {"image": "rust_n"},
                    "base_tint": [0.14, 0.16, 0.20],
                    "metalness": 0.78,
                    "rough_scale": 0.55, "rough_bias": 0.16,
                    "coat_weight": 0.28, "coat_roughness": 0.18,
                    "tex_scale": 9.0, "normal_strength": 0.65, "variation": 0.06,
                },
            },
            "mat_cast_iron_ball": {
                "program": "masonry_metal",
                "inputs": {
                    "diff_tex": {"image": "rust_d"},
                    "rough_tex": {"image": "rust_r"},
                    "norm_tex": {"image": "rust_n"},
                    "base_tint": [0.22, 0.23, 0.26],
                    "metalness": 0.90,
                    "rough_scale": 0.44, "rough_bias": 0.12,
                    "coat_weight": 0.35, "coat_roughness": 0.14,
                    "tex_scale": 10.0, "normal_strength": 0.85, "variation": 0.0,
                },
            },
            "mat_awning_red": {
                "inputs": {"base_color": [0.46, 0.07, 0.08], "specular_roughness": 0.62, "coat_weight": 0.18, "coat_roughness": 0.30},
            },
            "mat_awning_green": {
                "inputs": {"base_color": [0.05, 0.24, 0.16], "specular_roughness": 0.62, "coat_weight": 0.18, "coat_roughness": 0.30},
            },
            "mat_car_blue": {
                "inputs": {"base_color": [0.05, 0.14, 0.34], "base_metalness": 0.45, "specular_roughness": 0.22, "coat_weight": 0.92, "coat_roughness": 0.06},
            },
            "mat_car_taxi": {
                "inputs": {"base_color": [0.85, 0.56, 0.03], "base_metalness": 0.25, "specular_roughness": 0.24, "coat_weight": 0.90, "coat_roughness": 0.06},
            },
            "mat_car_green": {
                "inputs": {"base_color": [0.06, 0.24, 0.14], "base_metalness": 0.40, "specular_roughness": 0.22, "coat_weight": 0.92, "coat_roughness": 0.06},
            },
            "mat_car_cabin": {
                "inputs": {"base_color": [0.02, 0.03, 0.05], "specular_roughness": 0.06, "coat_weight": 0.95, "coat_roughness": 0.02},
            },
            "mat_hydrant_red": {
                "inputs": {"base_color": [0.68, 0.06, 0.05], "base_metalness": 0.20, "specular_roughness": 0.28, "coat_weight": 0.65, "coat_roughness": 0.12},
            },
            "mat_mailbox_blue": {
                "inputs": {"base_color": [0.06, 0.18, 0.48], "base_metalness": 0.35, "specular_roughness": 0.30, "coat_weight": 0.55, "coat_roughness": 0.14},
            },
            "mat_sodium_bulb": {
                "inputs": {"base_color": [1.0, 0.80, 0.46], "emission_color": [1.0, 0.66, 0.26], "emission_luminance": 44.0, "specular_roughness": 0.2},
            },
            "mat_mercury_bulb": {
                "inputs": {"base_color": [0.82, 0.92, 1.0], "emission_color": [0.72, 0.90, 1.0], "emission_luminance": 46.0, "specular_roughness": 0.2},
            },
            "mat_red_beacon": {
                "inputs": {"base_color": [0.85, 0.07, 0.05], "emission_color": [1.0, 0.08, 0.04], "emission_luminance": 32.0, "specular_roughness": 0.12},
            },
            "mat_bg_building": {
                "program": "bg_skyline",
                "inputs": {"wall_color": [0.014, 0.020, 0.034], "floor_freq": 24.0, "bay_freq": 13.0, "lit_floor_prob": 0.42, "lum": 0.52},
            },
            "mat_fog_carrier": {
                "program": "std/height_fog",
                "inputs": {
                    "density": 0.055, "falloff": 1.80, "base_height": 0.0,
                    "color": [0.62, 0.76, 0.96], "absorption_color": [0.02, 0.02, 0.03], "anisotropy": 0.66,
                },
            },
        }

        # Window-block materials. Each window geometry has its own material, so it becomes its own pieces
        # node with its own init_pos buffer; vork refuses materials changed after `vork sim rigid`.
        win_specs = {
            "mat_b1_win_g":   ("plaster",  [0.36, 0.12, 0.09], [1.0, 0.66, 0.24], [1.0, 0.84, 0.50], 0.08, 15.0, 1, 1, [0.058, 0.049, 0.11], 1.00, 10.5),
            "mat_b1_win_u":   ("plaster",  [0.36, 0.12, 0.09], [1.0, 0.62, 0.22], [1.0, 0.80, 0.48], 0.12, 13.0, 1, 1, [0.058, 0.033, 0.11], 0.86, 11.0),
            "mat_crane_cab":  ("metal",    [0.88, 0.62, 0.05], [1.0, 0.74, 0.30], [1.0, 0.88, 0.56], 0.15, 14.0, 1, 1, [0.060, 0.040, 0.060], 1.00, 13.0),
            "mat_b2_win_g":   ("concrete", [0.42, 0.45, 0.50], [0.95, 0.86, 0.68], [0.68, 0.88, 1.00], 0.70, 15.5, 2, 1, [0.058, 0.051, 0.11], 1.00, 13.5),
            "mat_b2_win_u":   ("concrete", [0.42, 0.45, 0.50], [0.95, 0.86, 0.68], [0.68, 0.88, 1.00], 0.74, 13.5, 2, 1, [0.058, 0.034, 0.11], 0.84, 14.0),
            "mat_b3_win_g":   ("plaster",  [0.64, 0.58, 0.48], [1.0, 0.66, 0.24], [1.0, 0.84, 0.52], 0.12, 15.0, 1, 1, [0.044, 0.049, 0.10], 1.00, 15.5),
            "mat_b3_win_u":   ("plaster",  [0.64, 0.58, 0.48], [1.0, 0.64, 0.24], [1.0, 0.82, 0.52], 0.16, 13.0, 1, 1, [0.044, 0.033, 0.10], 0.84, 16.0),
            "mat_b4_win_g":   ("plaster",  [0.22, 0.26, 0.34], [1.0, 0.68, 0.28], [0.76, 0.90, 1.00], 0.20, 15.0, 1, 1, [0.036, 0.048, 0.08], 1.00, 16.5),
            "mat_b4_win_u":   ("plaster",  [0.22, 0.26, 0.34], [1.0, 0.68, 0.28], [0.76, 0.90, 1.00], 0.26, 13.0, 1, 1, [0.036, 0.032, 0.08], 0.86, 17.0),
            "mat_b4_lantern": ("plaster",  [0.24, 0.28, 0.36], [1.0, 0.72, 0.28], [1.0, 0.88, 0.56], 0.10, 18.0, 2, 1, [0.094, 0.068, 0.098], 1.00, 18.0),
        }
        for mname, (tpre, tint, cwarm, ccool, cmix, lum, wcols, wrows, bsz, lprob, soff) in win_specs.items():
            buf_name = f"init_pos_{mname}"
            self.buffers[buf_name] = {"type": "vec3", "data": [[0.0, 0.0, 0.0]]}
            self.materials[mname] = {
                "program": "facade_block",
                "inputs": {
                    "diff_tex": {"image": f"{tpre}_d"},
                    "rough_tex": {"image": f"{tpre}_r"},
                    "norm_tex": {"image": f"{tpre}_n"},
                    "inst_tr": {"attribute": "TRANSLATION"},
                    "init_pos": {"buffer": buf_name},
                    "base_tint": tint,
                    "win_color_warm": cwarm,
                    "win_color_cool": ccool,
                    "win_cool_mix": cmix,
                    "win_luminance": lum,
                    "win_cols": float(wcols),
                    "win_rows": float(wrows),
                    "box_size": bsz,
                    "lit_prob": lprob,
                    "seed_offset": soff,
                },
            }

        # 4 Breakable Neon Sign materials (Electric Cyan, Hot Magenta x2, Emerald Green — 1-to-1 per pieces node)
        neon_specs = {
            "mat_neon_magenta_b1": ([1.0, 0.12, 0.56], 25.0, [0.072, 0.022, 0.016], 1.0, 21.0),
            "mat_neon_cyan":       ([0.06, 0.92, 1.0], 27.0, [0.024, 0.145, 0.018], 0.0, 22.0),
            "mat_neon_magenta_b3": ([1.0, 0.14, 0.62], 25.0, [0.095, 0.024, 0.014], 1.0, 24.0),
            "mat_neon_emerald":    ([0.08, 1.0, 0.44], 25.0, [0.082, 0.022, 0.016], 1.0, 23.0),
        }
        for mname, (ncol, nlum, bsz, pmode, soff) in neon_specs.items():
            buf_name = f"init_pos_{mname}"
            self.buffers[buf_name] = {"type": "vec3", "data": [[0.0, 0.0, 0.0]]}
            self.materials[mname] = {
                "program": "neon_sign",
                "inputs": {
                    "inst_tr": {"attribute": "TRANSLATION"},
                    "init_pos": {"buffer": buf_name},
                    "neon_color": ncol,
                    "neon_luminance": nlum,
                    "box_size": bsz,
                    "pattern_mode": pmode,
                    "seed_offset": soff,
                },
            }

        self.materials["mat_film_finish"] = {
            "program": "film_finish",
            "inputs": {"vignette_strength": 0.26, "grain_strength": 0.0055, "frame_seed": 0.0},
        }

    def build_cameras(self):
        cam_nodes = [
            {
                "type": "camera", "name": "cam_wide",
                "translation": [0.06, 0.24, 1.40],
                "rotation": quat_from_lookat([0.06, 0.24, 1.40], [0.02, 0.20, -0.30]),
                "material": {
                    "program": "std/camera",
                    "inputs": {"lens": 35.0, "sensor_width": 36.0, "clip_start": 0.02, "clip_end": 25.0,
                               "use_dof": True, "focus_distance": 1.70, "aperture_fstop": 5.0, "aperture_blades": 7},
                },
            }
        ]
        return cam_nodes

    def build_all(self):
        self.build_materials()
        self.build_stage_and_props()
        self.build_ramp_and_ball()

        # Building 1: Crimson Red Brick Tenement (X=-0.60, Z=-0.36, 5 stories, water tank, fire escape, magenta neon)
        self.build_detailed_building(
            "b1", cx=-0.60, cz=-0.36, w=0.165, d=0.155, n_stories=5, story_h=0.066,
            brick_mat="mat_brick_red", trim_mat="mat_concrete_dark", slab_mat="mat_concrete_slab", win_mat="mat_b1_win",
            base_mass_scale=1.0, roof_mass=0.55, roof_pent_mass=0.45,
            has_water_tank=True, has_fire_escape=True, awning_mat="mat_awning_red",
            neon_spec=("awning", "mat_neon_magenta_b1", [0.072, 0.022, 0.016], 0.03),
            ground_friction=0.80, upper_friction=0.56,
        )

        # Yellow Steel Tower Crane (X=-0.34, Z=-0.35)
        self.build_crane()

        # Building 2: Cool Slate-Grey Concrete Office Tower (X=+0.085, Z=-0.34, 6 stories, heavy roof house, vertical cyan neon)
        self.build_detailed_building(
            "b2", cx=0.085, cz=-0.34, w=0.165, d=0.155, n_stories=6, story_h=0.068,
            brick_mat="mat_concrete_grey", trim_mat="mat_concrete_dark", slab_mat="mat_concrete_slab", win_mat="mat_b2_win",
            base_mass_scale=1.15, roof_mass=1.40, roof_pent_mass=1.75,
            has_water_tank=False, has_fire_escape=False, awning_mat=None,
            neon_spec=("sidewalk_right", "mat_neon_cyan", [0.024, 0.145, 0.018], 0.08),
            ground_friction=0.86, upper_friction=0.58,
        )

        # Building 3: Cream Limestone/Stucco Loft Building (X=+0.422, Z=-0.31, 5 stories)
        self.build_detailed_building(
            "b3", cx=0.422, cz=-0.31, w=0.135, d=0.145, n_stories=5, story_h=0.066,
            brick_mat="mat_cream_stucco", trim_mat="mat_concrete_dark", slab_mat="mat_concrete_dark", win_mat="mat_b3_win",
            base_mass_scale=0.72, roof_mass=0.62, roof_pent_mass=0.88,
            has_water_tank=True, has_fire_escape=True, awning_mat="mat_awning_green",
            neon_spec=("roof_front", "mat_neon_magenta_b3", [0.095, 0.024, 0.014], 0.035),
            ground_friction=0.84, upper_friction=0.54,
        )

        # Building 4: Dark Slate-Blue Corner Clock/Belfry Spire (X=+0.68, Z=-0.25, 5 stories + golden clock lantern + emerald neon)
        self.build_detailed_building(
            "b4", cx=0.68, cz=-0.25, w=0.120, d=0.125, n_stories=5, story_h=0.064,
            brick_mat="mat_slate_blue", trim_mat="mat_concrete_dark", slab_mat="mat_concrete_slab", win_mat="mat_b4_win",
            base_mass_scale=0.48, roof_mass=0.22, roof_pent_mass=0.35,
            is_lantern_top=True, awning_mat="mat_awning_green",
            neon_spec=("awning", "mat_neon_emerald", [0.082, 0.022, 0.016], 0.03),
            ground_friction=0.70, upper_friction=0.46,
        )

        self.build_parked_cars_and_street_props()
        self.verify_no_overlaps()

        scene = {
            "version": 2,
            "render": {
                "resolution": [1920, 1080],
                "fps": FPS,
                "duration": SIM_DURATION,
                "camera": "cam_wide",
                "motion_blur": {"shutter": 0.5, "position": "center"},
            },
            "composition": {
                "space": "3d",
                "view": {"program": "std/agx", "inputs": {"exposure": 0.58, "look": "medium_high_contrast"}},
                "compositor": [
                    {"material": {"inputs": {"divisor": 2, "original": {"channel": "color"}, "stage": "prepare", "threshold": 1.05, "smoothness": 0.30}, "program": "std/bloom"}, "name": "b0", "resolution": 0.5},
                    {"material": {"inputs": {"karis": True, "source": {"step": "b0"}, "stage": "downsample"}, "program": "std/bloom"}, "name": "b1", "resolution": 0.25},
                    {"material": {"inputs": {"source": {"step": "b1"}, "stage": "downsample"}, "program": "std/bloom"}, "name": "b2", "resolution": 0.125},
                    {"material": {"inputs": {"source": {"step": "b2"}, "stage": "downsample"}, "program": "std/bloom"}, "name": "b3", "resolution": 0.0625},
                    {"material": {"inputs": {"source": {"step": "b3"}, "stage": "downsample"}, "program": "std/bloom"}, "name": "b4", "resolution": 0.03125},
                    {"material": {"inputs": {"fine": {"step": "b3"}, "source": {"step": "b4"}, "stage": "upsample"}, "program": "std/bloom"}, "name": "u3", "resolution": 0.0625},
                    {"material": {"inputs": {"fine": {"step": "b2"}, "source": {"step": "u3"}, "stage": "upsample"}, "program": "std/bloom"}, "name": "u2", "resolution": 0.125},
                    {"material": {"inputs": {"fine": {"step": "b1"}, "source": {"step": "u2"}, "stage": "upsample"}, "program": "std/bloom"}, "name": "u1", "resolution": 0.25},
                    {"material": {"inputs": {"fine": {"step": "b0"}, "source": {"step": "u1"}, "stage": "upsample"}, "program": "std/bloom"}, "name": "u0", "resolution": 0.5},
                    {"material": {"inputs": {"levels": 5, "original": {"channel": "color"}, "source": {"step": "u0"}, "strength": 0.26, "saturation": 1.10, "clamp": True, "maximum": 14.0}, "program": "std/bloom"}, "name": "bloomed"},
                    {"material": "mat_film_finish"},
                ],
            },
            "images": {
                "asphalt_d": {"file": "tex/asphalt_05_diff_2k.jpg"},
                "asphalt_r": {"file": "tex/asphalt_05_rough_2k.jpg", "color_space": "Non-Color"},
                "asphalt_n": {"file": "tex/asphalt_05_nor_gl_2k.jpg", "color_space": "Non-Color"},
                "concrete_d": {"file": "tex/concrete_floor_01_diff_2k.jpg"},
                "concrete_r": {"file": "tex/concrete_floor_01_rough_2k.jpg", "color_space": "Non-Color"},
                "concrete_n": {"file": "tex/concrete_floor_01_nor_gl_2k.jpg", "color_space": "Non-Color"},
                "plaster_d": {"file": "tex/plaster_grey_04_diff_2k.jpg"},
                "plaster_r": {"file": "tex/plaster_grey_04_rough_2k.jpg", "color_space": "Non-Color"},
                "plaster_n": {"file": "tex/plaster_grey_04_nor_gl_2k.jpg", "color_space": "Non-Color"},
                "metal_d": {"file": "tex/metal_plate_02_diff_2k.jpg"},
                "metal_r": {"file": "tex/metal_plate_02_rough_2k.jpg", "color_space": "Non-Color"},
                "metal_n": {"file": "tex/metal_plate_02_nor_gl_2k.jpg", "color_space": "Non-Color"},
                "rust_d": {"file": "tex/rust_coarse_01_diff_2k.jpg"},
                "rust_r": {"file": "tex/rust_coarse_01_rough_2k.jpg", "color_space": "Non-Color"},
                "rust_n": {"file": "tex/rust_coarse_01_nor_gl_2k.jpg", "color_space": "Non-Color"},
            },
            "programs": {
                "wet_street": {"file": "shaders/wet_street.slang"},
                "facade_block": {"file": "shaders/facade_block.slang"},
                "masonry_metal": {"file": "shaders/masonry_metal.slang"},
                "neon_sign": {"file": "shaders/neon_sign.slang"},
                "bg_skyline": {"file": "shaders/bg_skyline.slang"},
                "film_finish": {"file": "shaders/film_finish.slang"},
            },
            "buffers": self.buffers,
            "geometry": self.geometries,
            "materials": self.materials,
            "nodes": self.static_nodes + self.lights + self.build_cameras(),
        }
        return scene

    def request(self, scene):
        """The request `vork sim rigid` reads: the scene plus the bodies and colliders."""
        return {
            "scene": scene,
            "options": {
                "name": "cb",
                "dt": SIM_DT,
                "seed": 42,
                "gravity": [0.0, GRAVITY_Y, 0.0],
                "body": self.bodies,
                "collider": self.colliders,
            },
        }
