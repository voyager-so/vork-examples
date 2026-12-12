from retarget import retarget, parents
from tailor import coat
import numpy as np, shutil, random
from pathlib import Path
from scipy.spatial.transform import Rotation
from math import *


def crowd(root, buf, geo, nodes, mats, images, animate, test=False):
    rng = random.Random(19431012)
    cast = [p for p in sorted(Path("generated/cast").glob("*.npz")) if not p.name.startswith("Military")]
    people = {}
    walk = [
        "02_01",
        "07_01",
        "07_02",
        "07_03",
        "07_04",
        "07_06",
        "08_01",
        "08_04",
        "08_11",
        "37_01",
        "81_04",
        "82_11",
        "82_13",
        "104_19",
    ]
    wait = ["77_02", "77_02", "137_28", "40_10", "77_02", "19_08"]
    for path in cast:
        k = path.stem
        a = np.load(path)
        rest = a["rest"]
        atlas = path.with_suffix(".jpg")
        shutil.copyfile(atlas, root / atlas.name)
        images[k] = {"file": atlas.name}
        attr = {
            key: buf(a[s], t)
            for key, s, t in [
                ("POSITION", "P", "vec3"),
                ("NORMAL", "N", "vec3"),
                ("TEXCOORD_0", "UV", "vec2"),
                ("JOINTS_0", "J", "uvec4"),
                ("WEIGHTS_0", "W", "vec4"),
            ]
        }
        geo[k] = dict(attributes=attr, indices=buf(a["I"], "u32"))
        ibm = np.tile(np.eye(4), (len(rest), 1, 1))
        ibm[:, 3, :3] = -rest
        people[k] = rest, buf(ibm.reshape(-1, 16), "mat4")
    wardrobe = [k for k in people if k.startswith("Business")] + ["Delivery_Male_01", "Pilot_Female_01"]
    routes = []
    steps = np.linspace(0, 20, 81)

    def person(i, x, z, yaw, take, scale, code=None, route=False, level=0):
        k = code or rng.choice(wardrobe)
        rest, bind = people[k]
        prefix = "p%d_" % i
        phase = rng.random()
        surge = route and i < 38
        tempo = rng.uniform(1.12, 1.32) if surge else rng.uniform(0.855, 1.126)
        if route and not surge:
            tempo *= 1.08
        times, shift, quats, speed = retarget(rest, take, phase, tempo)
        # Randomize the traversals in space and time, rejecting intersecting body envelopes.
        if route:
            sign = 1 if surge else rng.choice([-1, 1])
            prior = np.array(routes)
            for attempt in range(210):
                x = rng.uniform(-5.69, 5.69)
                if surge:
                    z = rng.uniform(-16, -5)
                else:
                    z = rng.uniform(-22.9, 12.3) if sign > 0 else rng.uniform(1, 43.6)
                travel = 20 * speed * scale
                dest = rng.uniform(-5.45, 5.45)
                bend = rng.uniform(-1.3, 1.3)
                if abs(dest - x) > travel * 0.42:
                    continue

                def along(t):
                    u = t / 20
                    xx = x + (dest - x) * u + bend * np.sin(u * pi)
                    dx = (dest - x + bend * pi * np.cos(u * pi)) / 20
                    zz = z + sign * u * (travel**2 - (dest - x) ** 2) ** 0.5
                    return xx, zz, np.arctan2(dx, sign * speed * scale)

                xs, zs, _ = along(steps)
                if np.max(abs(xs)) > 5.97 or zs[-1] < -22.5 or zs[-1] > 43:
                    continue
                if len(prior):
                    dist = (prior[:, :, 0] - xs) ** 2 + (prior[:, :, 1] - zs) ** 2
                    if dist.min() < 0.681**2:
                        continue
                routes.append(np.column_stack([xs, zs]))
                yaw = along(0)[2]
                break
            else:
                return
        carrying = not test and speed > 0 and i % 7 in (1, 3) and "Child" not in k
        # Small persistent posture offsets on top of captured upper-body motion.
        if take not in ["13_04", "13_05", "14_30"]:
            pitch = rng.uniform(-0.025, 0.203)
            roll = rng.uniform(-0.047, 0.052)
            glance = rng.uniform(-0.68, 0.68) * np.exp(
                -(((times - rng.uniform(1, 19)) / rng.uniform(0.71, 2.68)) ** 2)
            )
            angle = rng.uniform(-0.274, 0.274) + glance + 0.042 * np.sin(times * 1.97 + phase * 6)
            for j, p in [(1, 0.4), (2, 0.42), (3, 0.18)]:
                q = Rotation.from_quat(quats[j])
                quats[j] = (q * Rotation.from_euler("xz", [p * pitch, roll * p])).as_quat()
            quats[5] = (
                Rotation.from_quat(quats[5])
                * Rotation.from_euler("y", angle[:, None])
                * Rotation.from_euler("x", rng.uniform(-0.24, 0.19))
            ).as_quat()
        if speed:
            for jj in [7, 13]:
                delta = rng.uniform(-0.04, 0.62) if i % 4 or jj == 13 else rng.uniform(0.56, 0.96)
                quats[jj] = (Rotation.from_quat(quats[jj]) * Rotation.from_euler("x", -delta)).as_quat()
        if carrying:
            from retarget import align

            spine = Rotation.from_quat(quats[0])
            for jj in range(1, 4):
                spine = spine * Rotation.from_quat(quats[jj])
            sway = rng.uniform(0.059, 0.225) * np.sin(times * speed * 5.3 + phase * tau)
            arm = align(
                rest[13] - rest[12],
                np.column_stack([np.full_like(times, -0.22), -np.ones_like(times), sway - 0.07]),
            )
            fore = align(
                rest[14] - rest[13],
                np.column_stack([np.full_like(times, -0.17), -np.ones_like(times), sway + 0.18]),
            )
            quats[12] = (spine.inv() * arm).as_quat()
            quats[13] = (arm.inv() * fore).as_quat()
            quats[14] = np.tile([0, 0, 0, 1], (len(times), 1))
        timesbuf = buf(times, "f32")

        def track(key, field, v, t="vec4"):
            animate(key, field, dict(times=timesbuf, values=buf(v, t)))

        joints = [prefix + str(j) for j in range(len(rest))]
        rig = [dict(type="node", name=name, children=[]) for name in joints]
        for j, par in enumerate(parents):
            if j:
                rig[par]["children"].append(rig[j])
                rig[j]["translation"] = (rest[j] - rest[par]).tolist()
            else:
                track(joints[j], "translation", shift, "vec3")
            track(joints[j], "rotation", quats[j])
        if route and i % 7 in [0, 2]:
            overcoat = coat(k, rest, i % 3, buf, geo)
            nodes.append(
                dict(
                    type="mesh",
                    name=prefix + "coat",
                    geometry=overcoat,
                    materials=["felt" + str(rng.randrange(6))],
                    skin=dict(joints=joints, inverse_bind_matrices=bind),
                )
            )
        if (
            not test
            and "Pilot" not in k
            and "Child" not in k
            and rng.random() < (0.35 if "Female" in k else 0.625)
        ):
            h = rng.randrange(8)
            rig[5]["children"].append(
                dict(
                    type="mesh",
                    name=prefix + "hat",
                    geometry="hat" + str(h),
                    materials=["felt" + str(rng.randrange(6))],
                    translation=[0, 0.121 if "Female" in k else 0.128, 0.009],
                    rotation=Rotation.from_euler(
                        "zx", [rng.uniform(-0.12, 0.12), rng.uniform(-0.115, 0.055)]
                    )
                    .as_quat()
                    .tolist(),
                )
            )
        if carrying:
            item = "case" + str(i % 7)
            bag = dict(
                type="node",
                name=prefix + "bag",
                translation=[-0.024, -0.097, 0.021],
                children=[
                    dict(type="mesh", name=prefix + m, geometry=item + m, materials=[m])
                    for m in ["hide" + str(i % 7), "oak", "brass"]
                ],
            )
            rig[14]["children"].append(bag)
            track(
                bag["name"],
                "rotation",
                (fore.inv() * Rotation.from_euler("x", sway[:, None] * 0.56)).as_quat(),
            )
        rot = Rotation.from_euler("y", yaw).as_quat().tolist()
        parent = prefix + "root"

        def loc(t):
            return [x + sin(yaw) * t * speed * scale, level, z + cos(yaw) * t * speed * scale]

        nodes.append(
            dict(
                type="node",
                name=parent,
                rotation=rot,
                translation=loc(0),
                scale=[scale * rng.uniform(0.91, 1.16), scale, scale * rng.uniform(0.94, 1.13)],
                children=[rig[0]],
            )
        )
        if route:
            xx, zz, yy = along(times)
            track(parent, "translation", np.column_stack([xx, times * 0, zz]), "vec3")
            track(parent, "rotation", Rotation.from_euler("y", np.unwrap(yy)[:, None]).as_quat())
        elif speed:
            animate(parent, "translation", [[0, loc(0)], [20, loc(20)]])
        tint = rng.choice(
            [
                [0.76, 0.64, 0.51],
                [0.55, 0.6, 0.73],
                [0.86, 0.8, 0.69],
                [0.68, 0.73, 0.57],
                [0.96, 0.89, 0.82],
            ]
        )
        tint = (np.array(tint) * rng.uniform(0.58, 1.04)).tolist()
        mats[prefix] = dict(inputs=dict(base_color=dict(image=k, factor=tint), specular_roughness=0.63))
        nodes.append(
            dict(
                type="mesh",
                name=prefix + "actor",
                geometry=k,
                materials=[prefix],
                skin=dict(joints=joints, inverse_bind_matrices=bind),
            )
        )

    if test:
        for i, k in enumerate(wardrobe):
            person(i, (i % 6 - 2.5) * 1.3, -(i // 6) * 3, 0, walk[i % 8] if i < 6 else wait[i % 6], 1, k)
        return
    i = 0
    for i in range(150):
        person(i, 0, 0, 0, rng.choice(walk), rng.uniform(0.887, 1.074), route=True)
    i += 1
    # Dense far queues, looser parties at the back.
    for j in range(14):
        cx = rng.uniform(-8.3, 8.3)
        cz = rng.uniform(-24, -16)
        for a in range(2 + j % 2):
            theta = j + a * tau / (2 + j % 2)
            person(
                i,
                cx + 0.71 * sin(theta),
                cz + 0.71 * cos(theta),
                theta + pi,
                rng.choice(["77_02", "19_08", "18_08"]),
                rng.uniform(0.92, 1.07),
            )
            i += 1
    for s in (-1, 1):
        for j in range(5):
            x = s * (1.1 + 1.83 * j)
            person(i, x, -34.93, 0, "19_08", 1, "Pilot_Female_01" if j % 2 else "Business_Male_03")
            i += 1
            for m in range(rng.randint(5, 14)):
                xx = x - s * rng.uniform(0.44, 1.26)
                zz = -32.89 + 0.794 * m + rng.uniform(-0.133, 0.133)
                take = rng.choice(["77_02", "77_02", "19_08", "18_08"])
                person(i, xx, zz, pi + rng.uniform(-0.63, 0.63), take, rng.uniform(0.877, 1.079))
                i += 1
        for m in range(28):
            x = rng.uniform(0.65, 8.23) * s
            z = rng.uniform(-40.3, -36.2)
            person(i, x, z, rng.uniform(-pi, pi), rng.choice(wait), rng.uniform(0.89, 1.075))
            i += 1
    # Measured out-and-back paths. Most of the travelers are in the public aisle.
    for u in range(5):
        person(
            i,
            (-1) ** u * 5.82,
            -21 + u * 7,
            0,
            rng.choice(["91_18", "91_22", "91_29"]),
            rng.uniform(0.89, 1.027),
        )
        i += 1
    for z in [-35, -23, -11, 1, 13]:
        for j in [-1, 1]:
            person(i, 8.41 * j, z, -j * pi / 2, "77_02", 1, "Pilot_Male_0" + str((i % 2) + 1))
            i += 1
    for x, z in [(4.8, -12), (-5.16, 3), (5.36, -27)]:
        person(i, x, z, -0.4, "77_02", 0.94, "Female_Child_02")
        i += 1
        person(i, x + 0.66, z + 0.14, -1.6, "19_08", 1, "Business_Female_03")
        i += 1
    # Small parties pause off the main walking lanes.
    for u in range(6):
        center = -34 + u * 6
        if center in [-10, -16]:
            continue
        for v in range(2 + u % 2):
            angle = tau * v / (2 + u % 2) + u
            person(
                i,
                (-1) ** u * 6.48 + 0.6 * sin(angle),
                center + 0.79 * cos(angle),
                angle + pi,
                ["18_08", "19_08", "77_02"][v],
                rng.uniform(0.92, 1.04),
            )
            i += 1
    for s in [-1, 1]:
        for z in range(-42, 43, 6):
            if z in (-18, -30, 18, 24):
                continue
            x = 8.51 * s
            for j in [-1, 1]:
                person(
                    i,
                    x + rng.uniform(-0.15, 0.15),
                    z + j * 0.88,
                    pi if j == 1 else 0,
                    rng.choice(wait),
                    rng.uniform(0.89, 1.06),
                )
                i += 1
        for z in range(-36, 37, 12):
            for slot in rng.sample(range(5), rng.randint(2, 4)):
                person(
                    i,
                    7 * s + 0.25,
                    z + (slot - 2) * 0.76,
                    pi / 2,
                    rng.choice(["13_04", "13_05", "14_30"]),
                    1,
                )
                i += 1
        # Transverse concourses. The full-length walks contain deceleration and a real turn.
        for a in range(-42, 43, 12):
            for j in range(4):
                tx = (10.48 if j % 2 else 18.81) * s
                tz = a + 1.13 * (j - 1.5)
                person(
                    i,
                    tx,
                    tz,
                    (pi / 2 if j % 2 else -pi / 2) * s,
                    rng.choice(["91_18", "91_22", "91_29"]),
                    rng.uniform(0.914, 1.081),
                )
                i += 1
            for j in range(rng.randint(2, 6)):
                xx = rng.uniform(11.21, 18.72) * s
                zz = a + rng.choice([-1, 1]) * 3.08
                person(
                    i,
                    xx,
                    zz,
                    0 if zz < a else pi,
                    rng.choice(["77_02", "18_08", "19_08"]),
                    rng.uniform(0.898, 1.057),
                )
                i += 1
        for j in range(18):
            person(
                i,
                22.29 * s,
                rng.uniform(-39, 37),
                rng.choice([0, pi]),
                rng.choice(["91_22", "91_29", "77_02"]),
                rng.uniform(0.921, 1.01),
                level=4.855,
            )
            i += 1
        # Attendants and bystanders at the recessed counters, away from the walking lanes.
        for z in range(-39, 40, 3):
            person(
                i, s * 22.21, z + rng.uniform(-0.66, 0.66), -s * pi / 2, "77_02", rng.uniform(0.94, 1.01)
            )
            i += 1
        for z in range(-38, 39, 4):
            person(
                i,
                s * rng.uniform(19.82, 20.42),
                z,
                rng.uniform(-pi, pi),
                rng.choice(wait),
                rng.uniform(0.92, 1.06),
            )
            i += 1
