"""Detail families for the 1910 concourse. Measurements are in metres."""

from math import pi, cos, sin, tau
import numpy as np
from lettering import lettering


def penn_clock(z, beam, box, turn, parts, rounded, iron, brass, dial):
    # HABS 09 shows radial Roman numerals, a solid internal ring, dots, and an ornamental hanger.
    center = 8.05

    def p(a, r, d):
        return np.array([r * sin(a), center + r * cos(a), z + d])

    def rim(ra, rb, da, db, m):
        for i in range(128):
            a = i * tau / 128
            b = (i + 1) * tau / 128
            rounded[m].append(np.array([[p(a, ra, da), p(b, ra, da), p(b, rb, db), p(a, rb, db)]]))
        parts[m]

    for args in [
        (0.0002, 1.4, 0.01, 0.01, dial),
        (0.001, 1.46, -0.2, -0.2, iron),
        (1.39, 1.57, 0.07, 0.07, iron),
        (1.57, 1.57, 0.07, -0.2, iron),
        (1.525, 1.54, 0.088, 0.088, brass),
        (1.42, 1.45, 0.093, 0.093, brass),
        (1.33, 1.415, 0.04, 0.04, iron),
        (0.58, 0.653, 0.052, 0.052, iron),
        (0.674, 0.69, 0.067, 0.067, brass),
        (1.16, 1.225, 0.049, 0.049, iron),
        (0.002, 0.118, 0.206, 0.206, iron),
        (0.002, 0.053, 0.216, 0.216, brass),
    ]:
        rim(*args)
    for i in range(60):
        a = tau * i / 60
        r = 0.032 if i % 5 else 0.049
        q = p(a, 1.288, 0.079)
        box(*q, r, r, 0.026, iron)
        if not i % 5:
            box(*p(a, 1.47, 0.12), 0.045, 0.045, 0.031, brass)
    for h, letter in enumerate(
        ["XII", "I", "II", "III", "IIII", "V", "VI", "VII", "VIII", "IX", "X", "XI"]
    ):
        a = tau * h / 12
        right = np.array([cos(a), -sin(a), 0])
        up = np.array([sin(a), cos(a), 0])
        widths = [0.076 if c == "I" else 0.206 for c in letter]
        u = -sum(widths) / 2
        for c, w in zip(letter, widths):

            def xy(x, y):
                return p(a, 0.914, 0.074) + right * (u + x * w) + up * y

            if c == "I":
                beam(xy(0.5, -0.238), xy(0.5, 0.238), 0.037, iron)
            else:
                beam(xy(0, 0.238), xy(0.5 if c == "V" else 1, -0.238), 0.046, iron)
                beam(xy(1, 0.238), xy(0.5 if c == "V" else 0, -0.238), 0.028, iron)
            for k in [-1, 1]:
                beam(xy(0, 0.232 * k), xy(1, 0.232 * k), 0.022, iron)
            u += w
    for a, L, w in [(0, 1.174, 0.047), (-pi / 2, 0.839, 0.075)]:
        beam(p(a, -0.28, 0.164), p(a, L, 0.164), w, iron)
        q = p(a, L * 0.62, 0.166)
        for t in range(16):

            def bead(i):
                return q + np.array([cos(i * pi / 8) * w * 1.3, sin(i * pi / 8) * w * 1.3, 0])

            beam(bead(t), bead(t + 1), w * 0.56, iron)
    # A pair of scrolls and suspension rods lock the rim to the diagonal truss.
    for side in (-1, 1):
        box(side * 0.19, 16.94, z, 0.064, 14.2, 0.064, iron)
        beam((side * 0.83, 9.35, z), (side * 0.05, 10.41, z), 0.073, iron)
        for i in range(30):

            def volute(t):
                a = t * pi / 12
                return (
                    side * (0.29 + (0.39 - 0.009 * t) * cos(a)),
                    9.79 + (0.39 - 0.009 * t) * sin(a),
                    z + 0.035,
                )

            beam(volute(i), volute(i + 1), 0.04, iron)
    for y in [9.63, 10.4, 11.3, 15, 19, 22]:
        box(0, y, z, 0.54, 0.091, 0.145, brass if y < 11 else iron)
    turn(0, z, brass, (6.25, 0.04, 0.04), (6.33, 0.135, 0.135), (6.47, 0.093, 0.093), (6.53, 0.16, 0.16))


def balcony(beam, box, turn, mat, stone, iron, brass, wood, lamp, ivory, r):
    # HABS 08 and 09: deep rear return, three tunnel openings, high arcade and a stair kiosk.
    blue = mat("oxidized", [0.035, 0.064, 0.067], 0.47, base_metalness=0.38)
    dark = mat("unlit", [0.018, 0.014, 0.009], 0.76)
    flesh = mat("sand", [0.305, 0.226, 0.131], 0.69)
    cream = mat(
        "glow", [0.39, 0.31, 0.24], 0.68, emission_luminance=0.086, emission_color=[1, 0.75, 0.41]
    )
    honey = mat("bronzed", [0.134, 0.062, 0.026], 0.36)
    burgundy = mat("burgundy", [0.129, 0.016, 0.012], 0.63)
    moss = mat("verdigris", [0.034, 0.122, 0.096], 0.66)
    paper = mat("stock", [0.53, 0.465, 0.319], 0.83)
    merchandise = [paper, burgundy, honey, blue, ivory, moss, wood]
    for x in [-27, -14, 0, 14, 27]:
        box(x, 2.55, -47.95, 11.4, 5.1, 2.3, dark)
        for k in [-1, 1]:
            box(x + 5.55 * k, 2.62, -46.25, 0.86, 5.26, 0.98, stone)
            for h in [0.19, 0.5, 4.46, 4.83]:
                box(x + 5.55 * k, h, -46.25, 1.12, 0.17, 1.26, flesh)
        for j in range(-4, 5):
            xx = x + j * 1.13
            box(xx, 2.31, -46.63, 1.083, 4.14, 0.11, wood)
            box(xx, 2.79, -46.54, 0.925, 2.86, 0.063, r.choice([blue, cream, dark, honey]))
            for row in range(2):
                box(xx, 2.19 + row, -46.472, 0.857, 0.062, 0.071, wood)
            box(xx, 3.97, -46.41, 0.793, 0.066, 0.08, lamp)
            for i in [-1, 0, 1]:
                box(xx, 2.83 + i * 0.71, -46.49, 0.966, 0.046, 0.052, brass)
            box(xx, 2.78, -46.49, 0.042, 2.94, 0.062, brass)
            box(xx, 0.87, -46.54, 0.92, 0.8, 0.078, flesh)
            box(xx + 0.34, 1.17, -46.45, 0.041, 0.45, 0.06, brass)
        for i in range(24):
            a = i * pi / 24

            def ar(t):
                return (x + 5.31 * cos(t), 8.8 + 4.86 * sin(t), -47.22)

            beam(ar(a), ar(a + pi / 24), 0.623, stone, 0.73)
        for j in range(-5, 6):
            h = 3.96 * max(0.01, 1 - (j / 5.51) ** 2) ** 0.5
            box(x + 0.897 * j, 8.65 + h / 2, -47.63, 0.837, h, 0.17, blue if j % 3 else dark)
            for k in range(int(h / 0.54)):
                box(x + 0.897 * j, 8.69 + k * 0.54, -47.48, 0.88, 0.039, 0.095, iron)
        box(x, 7.25, -47.78, 10.32, 2.9, 0.45, stone)
        for k in [-1, 1]:
            box(x + k * 5.37, 8.991, -47.36, 1.33, 8.09, 0.89, flesh)
            for y in (5, 8.74, 13.7):
                box(x + k * 5.37, y, -47.28, 1.49, 0.19, 1.08, stone)
        for j in range(-2, 3):
            xx = x + j * 1.84
            box(xx, 7.04, -47.47, 1.69, 2.31, 0.31, wood)
            box(xx, 7.41, -47.21, 1.29, 1.41, 0.27, r.choice([cream, blue, dark, honey]))
            for row in range(3):
                box(xx, 6.94 + 0.431 * row, -47.036, 1.324, 0.038, 0.081, iron)
            for k in [-0.47, 0, 0.47]:
                box(xx + k, 7.42, -47.021, 0.041, 1.46, 0.079, iron)
    for ww, y, d, h in [(61, 4.6, 4.9, 0.24), (61, 4.88, 5.7, 0.37), (61, 5.1, 6, 0.13)]:
        box(0, y, -47, ww, h, d, stone)
    for j in range(-98, 99):
        box(0.305 * j, 5.69, -44.13, 0.041, 1.05, 0.061, iron)
    for h in (5.25, 5.96, 6.23):
        box(0, h, -44.13, 60.5, 0.061, 0.068, brass)
    for i in range(-30, 31, 3):
        box(i, 5.75, -44.09, 0.105, 1.21, 0.1, iron)
        turn(i, -44.09, brass, (6.3, 0.079, 0.079), (6.41, 0.135, 0.135), (6.52, 0.017, 0.017))
    for u in (-17, 0, 17):
        box(u, 3.41, -45.83, 4.88, 0.668, 0.5, iron)
        lettering(beam, "EXIT" if u else "EIGHTH AVENUE", (u, 3.24, -45.549), (1, 0), 0.325, ivory)
    for s in [-1, 1]:
        for j in range(7):
            z = -36 + j * 12
            x = s * 24.61
            box(s * 26, 1.862, z, 3.29, 3.72, 11.89, wood)
            for sign in [-1, 1]:
                box(s * 23, 1.85, z + 5.94 * sign, 4.62, 3.72, 0.21, stone)
            box(s * 23.1, 0.12, z, 4.83, 0.24, 11.78, stone)
            for k in range(4):
                box(s * 23.24, 3.42, z - 4.26 + k * 2.88, 0.95, 0.062, 0.38, lamp)
            for off in [-4, 0, 4]:
                box(s * 23.98, 2.27, z + off, 0.87, 2.77, 3.91, honey)
                for tier in range(4):
                    yy = 1.07 + tier * 0.6
                    box(s * 23.488, yy, z + off, 0.19, 0.059, 3.8, brass)
                    for n in range(11):
                        box(
                            s * 23.411,
                            yy + 0.225,
                            z + off - 1.595 + 0.313 * n,
                            0.26,
                            r.uniform(0.24, 0.46),
                            r.uniform(0.17, 0.297),
                            r.choice(merchandise),
                        )
            for y, w, d, m in [
                (3.78, 6.99, 0.16, flesh),
                (4.12, 7.41, 0.46, stone),
                (4.5, 7.6, 0.32, flesh),
                (4.78, 7.83, 0.14, brass),
            ]:
                box(x, y, z, w, d, 11.98, m)
            for k in range(-5, 6):
                zz = z + k
                box(s * 21.379, 0.55, zz, 0.346, 1.08, 0.992, wood)
                box(s * 21.379, 2.23, zz + 0.5, 0.346, 2.66, 0.061, wood)
                box(s * 21.379, 3.39, zz, 0.346, 0.213, 1, wood)
                if (k + j) % 5 == 0:
                    box(s * 21.199, 2.18, zz, 0.052, 1.979, 0.83, r.choice([blue, burgundy, moss]))
                    for y in [1.35, 1.51, 1.64, 2.2, 2.65, 2.95]:
                        box(
                            s * 21.16,
                            y,
                            zz,
                            0.042,
                            r.choice([0.023, 0.085]),
                            r.uniform(0.4, 0.67),
                            ivory,
                        )
                elif k % 3:
                    box(s * 21.304, 1.37, zz, 0.18, 0.5, 0.94, stone)
                    for sub in range(4):
                        box(
                            s * 21.086,
                            1.78,
                            zz - 0.32 + sub * 0.21,
                            0.132,
                            r.uniform(0.17, 0.38),
                            0.17,
                            r.choice(merchandise),
                        )
                for y in (1.15, 2.6, 3.25):
                    box(s * 21.11, y, zz, 0.12, 0.051, 0.94, brass)
            box(s * 20.939, 1.09, z, 0.877, 0.102, 11.629, flesh)
            for k in [-1, 1]:
                box(s * 21, 4.88, z + k * 5.81, 0.31, 9.76, 0.31, iron)
                box(s * 21, 5.67, z + k * 4.11, 0.28, 1.63, 0.28, iron)
            for h in [5.02, 5.67, 6.13]:
                box(s * 20.91, h, z, 0.06, 0.061, 11.99, iron)
            for k in range(-20, 21):
                box(s * 20.91, 5.53, z + k * 0.289, 0.042, 1.24, 0.042, iron)
            title = ["TICKETS", "BAGGAGE", "TELEPHONES", "NEWS", "PARCELS", "TAXICABS", "INFORMATION"][
                (j + 2 * s) % 7
            ]
            box(s * 20.71, 4.135, z, 0.235, 0.555, 4.73, blue)
            lettering(beam, title, (s * 20.56, 4, z), (0, s), 0.285, ivory)


def kiosks(beam, box, turn, mat, stone, iron, brass, wood, lamp, ivory, r):
    enamel = mat("green", [0.032, 0.108, 0.083], 0.27)
    red = mat("claret", [0.23, 0.013, 0.02], 0.5)
    papers = [
        mat("press" + str(i), v)
        for i, v in enumerate(
            [
                [0.63, 0.56, 0.43],
                [0.71, 0.68, 0.63],
                [0.31, 0.26, 0.2],
                [0.12, 0.15, 0.18],
                [0.418, 0.27, 0.14],
            ]
        )
    ]
    for j, (x, z) in enumerate([(-7.31, -15.8), (7.45, -28.5), (-7.63, 16.6), (7.61, 26.48)]):
        paint = [enamel, wood, red, iron][j]
        for h, w, d, dy, m in [
            (0.096, 2.75, 1.68, 0.192, iron),
            (0.65, 2.65, 1.53, 1.04, paint),
            (1.19, 2.94, 1.84, 0.13, wood),
            (2.63, 3.31, 2.24, 0.24, paint),
            (2.82, 3.43, 2.26, 0.12, brass),
            (2.96, 3.36, 2.13, 0.2, paint),
        ]:
            box(x, h, z, w, dy, d, m)
        for s in [-1, 1]:
            for t in [-1, 1]:
                xx = x + 1.258 * s
                zz = z + 0.69 * t
                turn(
                    xx,
                    zz,
                    brass,
                    (1.218, 0.084, 0.084),
                    (1.361, 0.074, 0.074),
                    (1.417, 0.038, 0.038),
                    (2.348, 0.039, 0.039),
                    (2.421, 0.082, 0.082),
                    (2.567, 0.116, 0.116),
                )
                beam((xx, 3, zz), (x, 3.612, z), 0.057, paint)
            box(x, 2.48, z + s * 0.922, 2.58, 0.058, 0.112, lamp)
        lettering(
            beam,
            ["NEWSPAPERS", "INFORMATION", "TAXICABS", "MAGAZINES"][j],
            (x, 2.551, z + 1.14),
            (1, 0),
            0.176,
            ivory,
        )
        for k in range(-3, 4):
            box(x + 0.366 * k, 0.667, z + 0.784, 0.309, 0.782, 0.04, wood)
            box(x + 0.366 * k, 0.667, z + 0.821, 0.251, 0.695, 0.053, paint)
        for i in range(3):
            for k in range(7):
                xx = x - 0.969 + k * 0.317
                zz = z - 0.459 + 0.414 * i
                n = r.randint(3, 13)
                for page in range(n):
                    box(
                        xx + r.uniform(-0.014, 0.014),
                        1.271 + 0.017 * page,
                        zz,
                        0.302,
                        0.015,
                        0.397,
                        r.choice(papers[:3]),
                    )
                box(xx, 1.26 + 0.017 * n, zz, 0.248, 0.005, 0.16, r.choice(papers[2:]))
                box(xx, 1.26 + 0.017 * n, zz - 0.139, 0.248, 0.005, 0.036, iron)
        for k in range(3):
            yy = 1.44 + 0.28 * k
            box(x, yy, z - 0.631, 2.469, 0.065, 0.192, wood)
            for i in range(12):
                box(
                    x - 1.064 + 0.194 * i,
                    yy + 0.121,
                    z - 0.632,
                    0.184,
                    0.221,
                    0.111,
                    r.choice(papers + [red, enamel]),
                )
