"""2D tooth profiles: cycloidal watch wheels and pinions, winding wheels.

Watch going trains use cycloidal (not involute) teeth: the wheel is always the
driver, its addendum is an epicycloid rolled by a circle of half the pinion's
pitch diameter, and that same rolling circle makes the pinion flanks straight
radial lines. Outlines are returned counter-clockwise as (N, 2) arrays.
"""
import numpy as np

TAU = 2 * np.pi


def _rot(points, angle):
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


def epicycloid(base_radius, rolling_radius, t):
    """Point traced from (base_radius, 0) by a circle rolling outside, angle t."""
    k = (base_radius + rolling_radius) / rolling_radius
    return np.stack([
        (base_radius + rolling_radius) * np.cos(t) - rolling_radius * np.cos(k * t),
        (base_radius + rolling_radius) * np.sin(t) - rolling_radius * np.sin(k * t)], -1)


def wheel_addendum(teeth, module, pinion_leaves, samples=10):
    """Right flank of the addendum for a tooth centred on +x, pitch point first.

    Returns (points, full_height): the epicycloid from the pitch point up to the
    tooth centre line, and the height of the theoretical pointed tip.
    """
    rp = module * teeth / 2
    rho = module * pinion_leaves / 4
    half = np.pi / (2 * teeth)            # half tooth thickness angle at the pitch circle
    # find t where the flank (started at -half) reaches the centre line
    lo, hi = 0.0, 2 * half * 3
    for _ in range(60):
        mid = (lo + hi) / 2
        p = epicycloid(rp, rho, np.array([mid]))[0]
        if np.arctan2(p[1], p[0]) < half:
            lo = mid
        else:
            hi = mid
    t = np.linspace(0, lo, samples)
    pts = _rot(epicycloid(rp, rho, t), -half)
    tip = np.hypot(*pts[-1])
    return pts, tip - rp


def cycloidal_wheel(teeth, module, pinion_leaves, addendum_fraction=0.74,
                    dedendum=1.45, flank_samples=7, root_samples=5, tip_samples=3):
    """Outline of a driving wheel. Tooth 0 is centred on +x."""
    rp = module * teeth / 2
    rd = rp - dedendum * module
    half = np.pi / (2 * teeth)
    flank, full = wheel_addendum(teeth, module, pinion_leaves, 40)
    ra = rp + full * addendum_fraction
    radii = np.hypot(flank[:, 0], flank[:, 1])
    keep = flank[radii <= ra]
    # resample the kept flank
    idx = np.linspace(0, len(keep) - 1, flank_samples).round().astype(int)
    right = keep[idx]                       # from pitch point (angle -half) upward
    a_end = np.arctan2(right[-1, 1], right[-1, 0])     # negative
    # rounded tip: arc across the truncated top
    tip_ang = np.linspace(a_end, -a_end, tip_samples + 2)[1:-1]
    tip_r = ra + (full * (1 - addendum_fraction)) * 0.35 * np.cos(tip_ang / a_end * np.pi / 2)
    tip = np.stack([tip_r * np.cos(tip_ang), tip_r * np.sin(tip_ang)], -1)
    left = right[::-1] * [1, -1]
    # root: radial flanks down to a full-radius fillet tangent to both flanks
    pitch = TAU / teeth
    gap = pitch / 2 - half                  # half angular gap between radial flanks
    cf = rd / (1 - np.sin(gap))             # fillet centre radius
    rf = cf * np.sin(gap)
    centre = cf * np.array([np.cos(pitch / 2), np.sin(pitch / 2)])
    sweep = np.linspace(half - np.pi / 2, pitch - half - 3 * np.pi / 2, root_samples)
    root = centre + rf * np.stack([np.cos(sweep), np.sin(sweep)], -1)
    tooth = np.concatenate([right, tip, left, root])
    out = np.concatenate([_rot(tooth, i * pitch) for i in range(teeth)])
    return out


def pinion(leaves, module, addendum=None, dedendum=1.75, thickness=None,
           tip_samples=7, root_samples=6):
    """Outline of a driven pinion with radial flanks. Leaf 0 is centred on +x."""
    rp = module * leaves / 2
    if thickness is None:
        thickness = 1.05 if leaves <= 10 else 1.25
    if addendum is None:
        addendum = 0.855 if leaves <= 7 else (0.67 if leaves <= 10 else 0.625)
    half = thickness * module / 2 / rp      # half leaf angle at the pitch circle
    rd = rp - dedendum * module
    pitch = TAU / leaves
    # rounded (ogival/semicircular) addendum as a half superellipse over the pitch chord
    w = rp * np.sin(half)
    h = addendum * module
    u = np.linspace(-np.pi / 2, np.pi / 2, tip_samples)
    tip = np.stack([rp * np.cos(half) + h * np.cos(u), w * np.sin(u)], -1)
    # radial flanks down to the root circle, root arc to the next leaf
    root_ang = np.linspace(half, pitch - half, root_samples)
    root = np.stack([rd * np.cos(root_ang), rd * np.sin(root_ang)], -1)
    leaf = np.concatenate([tip, root])
    return np.concatenate([_rot(leaf, i * pitch) for i in range(leaves)])


def spur_wheel(teeth, module, addendum=0.9, dedendum=1.1, flank_angle=np.radians(20),
               crest=0.32, root_samples=4, thickness=0.43):
    """Symmetric winding-wheel teeth (ratchet, crown wheel): straight flanks, flat crest."""
    rp = module * teeth / 2
    ra, rd = rp + addendum * module, rp - dedendum * module
    pitch = TAU / teeth
    half_p = thickness * TAU / teeth / 2          # tooth thickness as a fraction of the pitch
    half_a = half_p - addendum * module * np.tan(flank_angle) / ra
    half_d = half_p + dedendum * module * np.tan(flank_angle) / rd
    half_a = max(half_a, crest * half_p)
    pts = [(ra, -half_a), (ra, half_a), (rd, half_d)]
    for a in np.linspace(half_d, pitch - half_d, root_samples + 2)[1:-1]:
        pts.append((rd, a))
    pts.append((rd, pitch - half_d))
    tooth = np.array([(r * np.cos(a), r * np.sin(a)) for r, a in pts])
    return np.concatenate([_rot(tooth, i * pitch) for i in range(teeth)])


def ratchet_wheel(teeth, tip_radius, depth, lean=0.0, root_round=3):
    """Saw (wolf-style) teeth for the winding ratchet; steep face leads when lean > 0."""
    pitch = TAU / teeth
    pts = []
    for i in range(teeth):
        a0 = i * pitch
        pts.append((tip_radius, a0))
        pts.append((tip_radius, a0 + pitch * 0.16))
        pts.append((tip_radius - depth, a0 + pitch * (0.62 + lean)))
        pts.append((tip_radius - depth, a0 + pitch * (0.84 + lean * 0.5)))
    return np.array([(r * np.cos(a), r * np.sin(a)) for r, a in pts])


def circle(radius, n=64, centre=(0.0, 0.0), start=0.0):
    a = start + np.arange(n) * TAU / n
    return np.stack([centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)], -1)


def involute_wheel(teeth, module, pressure_deg=25.0, addendum=0.95, dedendum=1.25, backlash=0.06,
                   flank_samples=7, tip_samples=3, root_samples=4):
    """Involute spur gear for the winding reduction, where pinions drive wheels. Tooth 0 on +x.

    backlash is the thinning of each tooth at the pitch circle, as a fraction of the module.
    """
    alpha = np.radians(pressure_deg)
    rp = module * teeth / 2
    rb = rp * np.cos(alpha)
    ra, rf = rp + addendum * module, rp - dedendum * module
    half_pitch = np.pi / (2 * teeth) - backlash * module / (2 * rp)     # half tooth angle at the pitch circle
    inv = lambda a: np.tan(a) - a
    start = max(rb, rf)
    radii = np.linspace(start, ra, flank_samples)
    half = half_pitch + inv(alpha) - inv(np.arccos(np.clip(rb / radii, -1, 1)))
    right = np.stack([radii * np.cos(-half), radii * np.sin(-half)], -1)
    tip_a = np.linspace(-half[-1], half[-1], tip_samples + 2)[1:-1]
    tip = np.stack([ra * np.cos(tip_a), ra * np.sin(tip_a)], -1)
    left = right[::-1] * [1, -1]
    pitch = TAU / teeth
    a0 = half[0]
    root_a = np.linspace(a0, pitch - a0, root_samples + 2)
    if start > rf + 1e-9:
        root = np.stack([rf * np.cos(root_a), rf * np.sin(root_a)], -1)      # radial flank below the base circle
    else:
        root = np.stack([rf * np.cos(root_a[1:-1]), rf * np.sin(root_a[1:-1])], -1)
    tooth = np.concatenate([right, tip, left, root])
    return np.concatenate([_rot(tooth, i * pitch) for i in range(teeth)])


def saw_wheel(teeth, tip_radius, depth, sense=-1, land=0.08, root_samples=0):
    """Pawl wheel: each tooth has a radial face and a sloping back.

    sense is the direction in which the wheel is driven (+1 counter-clockwise). In that
    direction a face looks backward, so a claw behind it pushes the wheel forward, and the
    back of each tooth falls away forward to the foot of the next face. A face is at angle 0.
    """
    pitch = TAU / teeth
    r1, r0 = tip_radius, tip_radius - depth
    pts = []
    for i in range(teeth):
        a = i * pitch
        pts += [(r1, a), (r1, a + land * pitch), (r0, a + pitch)]
    pts = np.array([(r * np.cos(sense * a), r * np.sin(sense * a)) for r, a in pts])
    return pts if sense > 0 else pts[::-1]
