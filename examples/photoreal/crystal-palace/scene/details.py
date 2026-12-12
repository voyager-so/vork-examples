from math import *


def add(obj, mat, q, B, R, H):
    for j in range(15):
        z = 14 - j * B
        for side in [-1, 1]:
            for k in range(3):
                a = side * 7.02
                b = z - k * B / 3
                obj("iron", (a, 0.48, b), (0.052, 0.96, 0.052), "c")
                obj("brass", (a, 0.96, b), (0.09, 0.09, 0.09), "s")
                obj("iron", (a, 0.89, b - B / 6), (0.042, 0.042, B / 3))
            for i in range(12):
                obj("iron", (side * 12, 4.9, z - i * B / 12), (0.032, 4, 0.032))
    # Mixed low planting and masonry at the foot of each court
    for side in (-1, 1):
        for j in range(15):
            z = 14 - (j + 0.5) * B
            obj("stone", (side * 15.25, 0.3, z), (2, 0.6, B))
            for y in [0.1, 0.62, 4.97, 5.23, 6.35]:
                obj("cream", (side * 15.4, y, z), (1.76, 0.17, B))
    # Continue through the distant crossing, with the axis of the south transept across the nave.
    radius = R
    centre = 14-15*B-radius
    obj("stone", (0, -0.17, centre - 23), (106, 0.32, 86))
    for i in range(-7, 8):
        x = i * B
        for side in [-1, 1]:
            obj("iron", (x, H/2, centre + side * radius), (0.42, H, 0.42), "c")
        for j in range(48):
            t = (j + 0.5) * pi / 48
            obj(
                "iron",
                (x, H + radius * sin(t), centre + radius * cos(t)),
                (0.17, radius * pi / 48 + 0.025, 0.18),
                "b",
                q(-t, 0),
            )
    for i in range(14):
        z = centre - radius - i * B
        for side in [-1, 1]:
            obj("iron", (side * R, H / 2, z), (0.4, H, 0.4), "c")
            for y in [7, 14, H]:
                obj("stone", (side * (R + 4), y, z - B / 2), (8, 0.52, B))
        for j in range(24):
            t = (j + 0.5) * pi / 24
            obj(
                "iron",
                (R * cos(t), H + R * sin(t), z),
                (0.16, R * pi / 24 + 0.03, 0.18),
                "b",
                q(t),
            )
    # High central crossing behind the continuation, below a ventilator.
    for i in range(-8,9):
        x=i*B
        for side in (-1,1):
            obj("iron",(x,16.46,-238+side*18.288),(.37,32.92,.37),"c")
        for j in range(32):
            t=pi*(j+.5)/32
            obj("iron",(x,32.92+18.288*sin(t),-238+18.288*cos(t)),(.21,1.82,.27),"b",q(-t,0))
    for i in range(-40,41):
        obj("iron",(i*.55,15,-258),(.092,30,.11))
    for y in range(34):
        obj("iron",(0,y,-258),(44,.1,.1))
    obj("umber",(0,-.108,-206),(28,.21,177))
    for i in range(22):
        z=-123-4.3*i
        for side in (-1,1):
            obj("iron",(side*R,10,z),(.182,20,.18),"c")
            obj("stone",(side*15.3,4,z),(.5,8,4.31))
    for i in range(1,32):
        t=i*pi/32
        y=H+R*sin(t)
        z=centre+R*cos(t)
        obj("bluepaint",(0,y,z),(102,.085,.085))
    for i in range(1,24):
        t=i*pi/24
        obj("bluepaint",(R*cos(t),H+R*sin(t),-168.6),(.082,.082,101))
    # Low courtyard screens and edge benches
    for side in [-1, 1]:
        for i in range(7):
            z = 5 - 2 * B * i
            x = side * 6.44
            for j in range(5):
                obj("umber", (x + side * j * 0.1, 0.47, z), (0.091, 0.056, 2.55))
            for j in range(4):
                obj(
                    "umber",
                    (x + side * (0.42 + j * 0.025), 0.61 + j * 0.11, z),
                    (0.05, 0.09, 2.55),
                )
            for j in (-1, 1):
                for offset in (0, 0.41):
                    obj("iron", (x + side * offset, 0.23, z + j), (0.075, 0.46, 0.08))
                obj(
                    "iron",
                    (x + side * 0.45, 0.7, z + j),
                    (0.05, 0.58, 0.06),
                    "b",
                    q(-side * 0.13),
                )
    for z in (centre-radius, centre+radius):
        for y in (7, 19.2, H):
            obj("iron", (0, y, z), (86, 0.21, 0.32))
            obj("iron", (0, y + 0.81, z), (86, 0.14, 0.24))
            for i in range(-26, 27):
                obj(
                    "iron",
                    (i * 0.88, y + 0.4, z),
                    (0.089, 1.19, 0.08),
                    "b",
                    q(0.84 * (-1) ** i),
                )
