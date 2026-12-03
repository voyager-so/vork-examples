"""Camera paths (metres). camera(name, times) -> pos0, tgt0, lens, fstop, tracks."""
import math
import numpy as np
import animate as an

DURATION_CAM = an.DURATION


def _orbit(az, el, dist, tgt):
    return [tgt[0] + dist * math.cos(el) * math.sin(az), tgt[1] + dist * math.sin(el), tgt[2] + dist * math.cos(el) * math.cos(az)]


def camera(name, times):
    if name == 'shot':
        from scipy.interpolate import PchipInterpolator
        # (t, azimuth deg, elevation deg, distance m, target xyz m before the lift, f-stop)
        # opens close over the comb (teeth and pins in focus), pulls back to the desk, follows the lift and the hang,
        # comes back down with the movement and ends pushing in while it plays
        K = [(0.0, -6, 31, 0.088, (-0.002, 0.0105, 0.008), 16),
             (1.2, -8, 30, 0.096, (-0.0018, 0.0105, 0.0075), 16),
             (5.0, -27, 12, 0.320, (0.003, 0.0220, 0.0), 11),
             (5.8, -29, 12, 0.330, (0.003, 0.0220, 0.0), 11),
             (8.2, -35, 15, 0.385, (0.004, 0.0135, -0.004), 11),
             (10.8, -44, 17, 0.400, (0.004, 0.0135, -0.004), 11),
             (13.4, -42, 16, 0.390, (0.004, 0.0135, -0.004), 11),
             (16.2, -35, 16, 0.300, (0.001, 0.0140, 0.0), 11),
             (18.4, -31, 15, 0.270, (0.0, 0.0150, 0.0), 11),
             (22.0, -22, 21, 0.200, (-0.001, 0.0115, 0.003), 13),
             (DURATION_CAM, -12, 27, 0.140, (-0.002, 0.0105, 0.007), 16)]
        kt = [k[0] for k in K]
        sp = [PchipInterpolator(kt, [k[i] for k in K]) for i in (1, 2, 3, 5)]
        st = [PchipInterpolator(kt, [k[4][i] for k in K]) for i in range(3)]

        def lift_m(t):
            # follow the whole-movement lift only, not the bedplate's own explode move
            return an.LIFT_H * 0.001 * float(an.smooth((t - an.LIFT_UP[0]) / (an.LIFT_UP[1] - an.LIFT_UP[0]))
                                             - an.smooth((t - an.LIFT_DOWN[0]) / (an.LIFT_DOWN[1] - an.LIFT_DOWN[0])))

        def at(t):
            tgt = [float(f(t)) for f in st]
            tgt[1] += lift_m(t)
            return _orbit(math.radians(float(sp[0](t))), math.radians(float(sp[1](t))), float(sp[2](t)), tgt), tgt
        fst = sp[3]
    else:
        v = [float(x) for x in name.split(',')]
        az, el, dist = v[:3]
        tgt = v[3:6] if len(v) >= 6 else [0.002, 0.016, 0.0]
        lens = v[6] if len(v) >= 7 else 70
        fstop = v[7] if len(v) >= 8 else 11

        def at(t):
            return _orbit(math.radians(az), math.radians(el), dist, tgt), tgt
        P = [at(float(t)) for t in times]
        pos0, tgt0 = P[0]
        focus = float(np.linalg.norm(np.subtract(pos0, tgt0)))
        return dict(pos0=pos0, tgt0=tgt0, lens=lens, fstop=fstop, focus=focus, tracks=[])
    P = [at(float(t)) for t in times]
    pos0, tgt0 = P[0]
    tracks = [(["nodes", "cam", "translation"], [[float(t), p[0]] for t, p in zip(times, P)]),
              (["nodes", "camtarget", "translation"], [[float(t), p[1]] for t, p in zip(times, P)])]
    focus = float(np.linalg.norm(np.subtract(pos0, tgt0)))
    tracks.append((["materials", "lens", "inputs", "focus_distance"],
                   [[float(t), float(np.linalg.norm(np.subtract(p[0], p[1])))] for t, p in zip(times, P)]))
    tracks.append((["materials", "lens", "inputs", "aperture_fstop"], [[float(t), float(fst(t))] for t in times]))
    return dict(pos0=pos0, tgt0=tgt0, lens=70, fstop=float(fst(times[0])), focus=focus, tracks=tracks)
