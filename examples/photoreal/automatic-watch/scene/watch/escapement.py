"""Swiss lever escapement geometry, constructed from its working angles.

Local frame: escape wheel centre O at the origin, pallet arbor P on +y, balance
staff B further along +y. The escape wheel turns clockwise (toward -angle). The
fork angle psi is counter-clockwise positive; the entry stone (on the left) is
engaged at psi = +bank, the exit stone at psi = -bank. The balance angle theta
is counter-clockwise positive and the impulse pin sits at B + r*(sin, -cos).

The construction follows the usual drafting order (lock, draw, lift divided
between stone and tooth, drop left over from the half pitch) but solves each
corner numerically instead of with a protractor, so the faces are exact for
the pivot geometry rather than small-angle approximations.
"""
import numpy as np

DEG = np.pi / 180


def rot(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def direction(angle):
    return np.array([np.cos(angle), np.sin(angle)])


def _bisect(fn, lo, hi, iterations=80):
    flo = fn(lo)
    for _ in range(iterations):
        mid = (lo + hi) / 2
        fm = fn(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


def design(
    teeth=20,
    toe_radius=2.40,          # radius of the tooth locking corner (toe)
    span_teeth=3.5,           # tooth pitches embraced by the pallets
    fork_length=3.20,         # pallet arbor to balance staff
    bank=5.5 * DEG,           # fork half travel between the bankings
    total_lock=2.0 * DEG,     # fork angle from rest to unlocked (drop lock + slide)
    lift=8.5 * DEG,           # fork lift after unlocking
    stone_lift=5.0 * DEG,     # part of the lift on the entry stone's impulse face
    pallet_width=4.5 * DEG,   # wheel angle while the toe crosses a stone face
    tooth_width=3.0 * DEG,    # wheel angle while a stone corner crosses the tooth face
    draw_entry=12.0 * DEG,
    draw_exit=13.5 * DEG,
    stone_length=0.80,
    pin_radius_from_staff=0.565,
    pin_radius=0.105,         # working radius of the impulse jewel face
    notch_clearance=0.016,
):
    pitch = 2 * np.pi / teeth
    gamma = span_teeth * pitch / 2
    R = toe_radius
    centre_distance = R / np.cos(gamma)
    P = np.array([0.0, centre_distance])
    B = P + np.array([0.0, fork_length])

    def stone(side):
        # side = +1 entry (rest at psi=+bank, unlocks clockwise), -1 exit
        rest = side * bank
        sense = -side                    # sign of the fork rotation that unlocks
        ang = np.pi / 2 + side * gamma
        u_r = direction(ang)
        u_t = np.array([np.sin(ang), -np.cos(ang)])     # clockwise tangent (wheel motion)
        draw = draw_entry if side > 0 else draw_exit
        f = np.cos(draw) * u_r + np.sin(draw) * u_t     # locking face, pointing outward
        T = R * u_r                                     # toe at rest on the locking face

        def corner_world(length, psi):
            c_fork = rot(-rest) @ (T - length * f - P)
            return P + rot(psi) @ c_fork

        psi1 = rest + sense * total_lock
        lock_len = _bisect(lambda l: np.hypot(*corner_world(l, psi1)) - R, 0.0, 0.3)
        c_fork = rot(-rest) @ (T - lock_len * f - P)
        c1 = P + rot(psi1) @ c_fork
        phi_c = np.arctan2(c1[1], c1[0])
        return dict(side=side, rest=rest, sense=sense, f=f, T=T, lock_len=lock_len,
                    c_fork=c_fork, psi1=psi1, phi_c=phi_c, u_r=u_r, u_t=u_t)

    entry, exit_ = stone(+1), stone(-1)

    # entry discharge corner: toe is on it after stone_lift of fork and pallet_width of wheel
    psi2 = entry['psi1'] + entry['sense'] * stone_lift
    d_world = R * direction(entry['phi_c'] - pallet_width)
    entry['d_fork'] = rot(-psi2) @ (d_world - P)
    entry['stone_lift'] = stone_lift
    # tooth heel: the entry discharge corner leaves it at the end of the lift
    psi3 = entry['psi1'] + entry['sense'] * lift
    d3 = P + rot(psi3) @ entry['d_fork']
    toe_angle3 = entry['phi_c'] - pallet_width - tooth_width
    heel = rot(-toe_angle3) @ d3                 # wheel frame, toe at (R, 0)
    heel_radius = np.hypot(*heel)

    # exit discharge corner: same pallet width; solve the stone's share of the lift so the
    # heel leaves the corner exactly at the end of the lift
    def exit_error(share):
        psi2x = exit_['psi1'] + exit_['sense'] * share
        dwx = R * direction(exit_['phi_c'] - pallet_width)
        d_fork = rot(-psi2x) @ (dwx - P)
        psi3x = exit_['psi1'] + exit_['sense'] * lift
        return np.hypot(*(P + rot(psi3x) @ d_fork)) - heel_radius

    share = _bisect(exit_error, 1.0 * DEG, lift - 0.5 * DEG)
    psi2x = exit_['psi1'] + exit_['sense'] * share
    exit_['d_fork'] = rot(-psi2x) @ (R * direction(exit_['phi_c'] - pallet_width) - P)
    exit_['stone_lift'] = share

    for s in (entry, exit_):
        f_fork = rot(-s['rest']) @ s['f']
        c, d = s['c_fork'], s['d_fork']
        poly = np.array([c, d, d + stone_length * f_fork, c + stone_length * f_fork])
        area = 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
        s['polygon'] = poly if area > 0 else poly[::-1]
        s['f_fork'] = f_fork

    # club tooth in the wheel frame: toe at (R, 0), +x outward, +y upstream.
    # The front face is undercut more than the draw so only the toe meets the locking
    # face; the impulse face runs back from the toe up to the heel.
    toe = np.array([R, 0.0])
    undercut = 24 * DEG
    front = np.array([-np.cos(undercut), np.sin(undercut)])      # from the toe inward
    perp = np.array([np.sin(undercut), np.cos(undercut)])        # upstream side of the arm
    toe_in = toe + 0.30 * front
    heel_in = heel + 0.12 * np.array([-1.0, 0.15])
    head = np.array([toe, heel, heel_in, toe_in])
    arm_len, arm_w0, arm_w1 = 0.66, 0.10, 0.17
    p0 = toe + 0.14 * front
    q0 = toe + (0.14 + arm_len) * front
    arm = np.array([p0, p0 + arm_w0 * perp, q0 + arm_w1 * perp, q0])
    rim_outer = np.hypot(*(toe + (0.14 + arm_len - 0.05) * front))

    # Fork notch and horns, fork frame (origin P, +y toward B at psi = 0).
    # With the fork resting on its banking the pin swings in obliquely, so the notch
    # corners must sit below the pin's path and the horns follow that path at a
    # clearance: both are solved from the path instead of drawn by eye.
    notch_half = pin_radius + notch_clearance / 2
    notch_bottom = fork_length - pin_radius_from_staff - pin_radius - 0.09
    thetas = np.radians(np.linspace(-80, -18, 1241))
    pin_world = B + pin_radius_from_staff * np.stack([np.sin(thetas), -np.cos(thetas)], -1)
    path = (pin_world - P) @ rot(-bank).T.T        # rotate by -bank: fork frame at psi=+bank
    path = (rot(-bank) @ (pin_world - P).T).T

    def corner_clear(y_top):
        return np.min(np.hypot(path[:, 0] + notch_half, path[:, 1] - y_top)) - (pin_radius + 0.012)

    notch_top = _bisect(corner_clear, notch_bottom + 0.05, fork_length)
    near = int(np.argmin(np.hypot(path[:, 0] + notch_half, path[:, 1] - notch_top)))
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], -1)       # left of travel
    if np.mean(normal[:, 1]) > 0:                                # want the lower-left side
        normal = -normal
    horn_pts = []
    for i in range(near - 40, -1, -90):
        clear = 0.012 + 0.03 * min(1.0, (near - i) / 300)
        horn_pts.append(path[i] + (pin_radius + clear) * normal[i])
        if horn_pts[-1][0] < -0.36:
            break
    horn = np.array(horn_pts) * [-1, 1]                          # stored for the +x side
    notch = dict(half_width=notch_half, bottom=notch_bottom, top=notch_top, horn=horn)

    return dict(
        teeth=teeth, pitch=pitch, gamma=gamma, R=R, centre_distance=centre_distance,
        P=P, B=B, fork_length=fork_length, bank=bank, total_lock=total_lock, lift=lift,
        pallet_width=pallet_width, tooth_width=tooth_width,
        entry=entry, exit=exit_, toe=toe, heel=heel, heel_radius=heel_radius,
        tooth_head=head, tooth_arm=arm, rim_outer=rim_outer,
        pin_r=pin_radius_from_staff, pin_radius=pin_radius, notch=notch,
        drop_nominal=pitch / 2 - pallet_width - tooth_width,
    )


def summary(g):
    e, x = g['entry'], g['exit']
    return {
        'escape_teeth': g['teeth'],
        'toe_radius_mm': g['R'],
        'heel_radius_mm': float(g['heel_radius']),
        'centre_distance_mm': float(g['centre_distance']),
        'fork_length_mm': g['fork_length'],
        'banking_half_angle_deg': g['bank'] / DEG,
        'total_lock_deg': g['total_lock'] / DEG,
        'lift_deg': g['lift'] / DEG,
        'entry_lock_face_mm': float(e['lock_len']),
        'exit_lock_face_mm': float(x['lock_len']),
        'entry_stone_lift_deg': e['stone_lift'] / DEG,
        'exit_stone_lift_deg': float(x['stone_lift'] / DEG),
        'nominal_drop_deg': g['drop_nominal'] / DEG,
        'impulse_pin_radius_mm': g['pin_r'],
    }
