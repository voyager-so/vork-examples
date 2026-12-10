"""Run the escapement simulation to its steady state and save one period.

Writes generated/sim/cycle.npz (uniformly sampled period of balance, fork and escape
wheel angles plus contact forces), generated/sim/events.json (impacts, for the sound)
and generated/sim/report.json (measured lock, lift, drop, amplitude, rate).
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scene'))
from watch import design as D, escapement as E, escsim as S, springs
from watch.parts_escapement import balance_inertia

DEG = np.pi / 180
OUT = ROOT / 'generated' / 'sim'


def turning_amplitudes(out):
    t, th, om = out[:, 0], out[:, 1], out[:, 2]
    idx = np.where(np.diff(np.sign(om)) != 0)[0]
    return t[idx], np.abs(th[idx])


def measure_drift(lib, g, amplitude, duration=0.75, **kw):
    pr = S.make_params(g, **kw)
    st = S.initial_state(g, amplitude)
    out, _ = S.run(lib, pr, st, duration, sample_dt=5e-6)
    t, amp = turning_amplitudes(out)
    per_period = (amp[-1] - amp[0]) / (len(amp) - 1) * 2
    period = (t[-1] - t[0]) / (len(t) - 1) * 2
    return per_period, period, amp[-1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = D.escapement_geometry()
    lib = S.build(ROOT)
    inertia, inertia_parts = balance_inertia()

    # hairspring: strip thickness that gives 4 Hz with this balance, from the solved elastica
    rest, length = springs.hairspring_rest()
    thetas = np.radians(np.arange(-300.0, 300.1, 6.0))
    shapes, energy = springs.solve_hairspring(rest, thetas)
    torque = np.gradient(energy, thetas)                       # per unit EI, 1/mm
    mid = np.abs(thetas) < np.radians(200)
    stiffness_ratio = float(np.polyfit(thetas[mid], torque[mid], 1)[0] * length)   # against EI/L
    h = D.HAIRSPRING
    k_needed = inertia * (2 * np.pi * D.FREQUENCY) ** 2
    thickness = (12 * k_needed * (length * 1e-3) / (h['youngs_modulus'] * h['height'] * 1e-3 * stiffness_ratio)) ** (1 / 3) * 1e3

    quality, target = 280.0, 285.0 * DEG
    torque_wheel = 1.0e-6 * inertia / 7.66e-10

    def equilibrium(torque):
        kw = dict(inertia_balance=inertia, torque_wheel=torque, quality=quality, frequency=D.FREQUENCY)
        a0, a1 = 265 * DEG, 295 * DEG
        d0, _, _ = measure_drift(lib, g, a0, **kw)
        d1, period, _ = measure_drift(lib, g, a1, **kw)
        for _ in range(4):
            a2 = a1 - d1 * (a1 - a0) / (d1 - d0)
            a0, d0 = a1, d1
            a1 = float(np.clip(a2, 200 * DEG, 320 * DEG))
            d1, period, _ = measure_drift(lib, g, a1, **kw)
            if abs(d1) < 0.01 * DEG:
                break
        return a1, d1, period, kw

    # the mainspring torque reaching the escape wheel sets the amplitude: tune it for the target
    for _ in range(3):
        a1, d1, period, kw = equilibrium(torque_wheel)
        if abs(a1 - target) < 0.4 * DEG:
            break
        torque_wheel *= (target / a1) ** 2.2
    # regulate: trim the spring rate so the loaded period is exactly 1/f
    rate_before = (1 / D.FREQUENCY - period) / (1 / D.FREQUENCY) * 86400
    kw['frequency'] = D.FREQUENCY * (period * D.FREQUENCY) ** 1.0
    d1, period2, amp_end = measure_drift(lib, g, a1, duration=1.0, **kw)

    # final run: settle one second, then record one period finely
    pr = S.make_params(g, **kw)
    st = S.initial_state(g, a1)
    S.run(lib, pr, st, 1.0, sample_dt=1e-4)
    t_start = st.t
    out, events = S.run(lib, pr, st, 0.52, sample_dt=1e-6)
    t = out[:, 0]
    th, om = out[:, 1], out[:, 2]
    # period boundaries: successive minima of theta (balance at its negative extreme)
    turn = np.where((np.sign(om[:-1]) < 0) & (np.sign(om[1:]) >= 0))[0]
    i0, i1 = turn[0], turn[1]
    T = t[i1] - t[i0]
    n = 25000
    tu = np.linspace(0, T, n, endpoint=False)
    seg = out[i0:i1 + 1]
    ts = seg[:, 0] - seg[0, 0]
    cyc = {name: np.interp(tu, ts, seg[:, col]) for name, col in
           (('theta', 1), ('omega', 2), ('psi', 3), ('phi', 5), ('f_entry', 7), ('f_exit', 8), ('f_pin', 9))}
    phi_step = seg[-1, 5] - seg[0, 5]
    cyc['phi'] = cyc['phi'] - seg[0, 5]
    np.savez(OUT / 'cycle.npz', t=tu, period=T, phi_step=phi_step, phi0=seg[0, 5], **cyc)

    ev = [dict(t=float(e[0] - t[i0]), kind=int(e[1]), speed=float(e[2]), where=float(e[3]))
          for e in events if t[i0] <= e[0] < t[i1]]
    json.dump(dict(period=float(T), kinds=['pin meets fork', 'tooth meets entry stone', 'tooth meets exit stone',
                                           'fork meets banking +', 'fork meets banking -'], events=ev),
              open(OUT / 'events.json', 'w'), indent=1)

    # ---- measurements over the recorded period
    psi, phi = seg[:, 3], seg[:, 5]
    fpin, fe, fx = seg[:, 9], seg[:, 7], seg[:, 8]
    thd = seg[:, 1] / DEG

    def beat(mask_theta):
        m = mask_theta & (np.abs(seg[:, 1]) < 60 * DEG)
        idx = np.where(m & (fpin > 0))[0]
        return idx[0], idx[-1]

    rising = seg[:, 2] > 0
    b0, b1 = beat(rising)
    c0, c1 = beat(~rising)
    lift_ccw = thd[b1] - thd[b0]
    lift_cw = thd[c0] - thd[c1]

    def drop(release_force, catch_force, window):
        lo, hi = window
        rel = np.where(release_force[lo:hi] > 0)[0]
        last = lo + rel[-1]
        nxt = last + np.where(catch_force[last:hi + 20000] > 0)[0][0]
        return (phi[last] - phi[nxt]) / DEG, (seg[nxt, 0] - seg[last, 0]) * 1e3

    drop_entry, drop_entry_ms = drop(fe, fx, (b0, b1 + 2000))
    drop_exit, drop_exit_ms = drop(fx, fe, (c0, min(c1 + 2000, len(seg) - 20001)))
    recoil = (phi[b0:b1].max() - phi[b0]) / DEG
    report = {
        'design': D.report(),
        'escapement_geometry': E.summary(g),
        'balance': {
            'inertia_kg_m2': inertia, 'inertia_mg_cm2': inertia * 1e7 * 1e3 / 1e3 * 1e3 / 1e3 * 1.0,
            'inertia_parts_kg_m2': inertia_parts,
            'spring_rate_N_m_per_rad': k_needed,
        },
        'hairspring': {
            'length_mm': float(length), 'turns': float(D.HAIRSPRING_TURNS), 'height_mm': h['height'],
            'youngs_modulus_Pa': h['youngs_modulus'],
            'stiffness_vs_EI_over_L': stiffness_ratio,
            'thickness_for_4Hz_mm': float(thickness), 'thickness_modelled_mm': h['thickness'],
        },
        'simulation': {
            'time_step_s': pr.dt, 'drive_torque_at_escape_wheel_N_m': torque_wheel, 'balance_quality_factor': quality,
            'friction_coefficient': pr.mu, 'escape_wheel_inertia_kg_m2': pr.I_wheel, 'fork_inertia_kg_m2': pr.I_fork,
            'amplitude_deg': float(amp_end / DEG), 'amplitude_drift_deg_per_period': float(d1 / DEG),
            'period_s': float(T), 'frequency_hz': float(1 / T),
            'rate_before_regulation_s_per_day': float(rate_before),
            'rate_after_regulation_s_per_day': float((1 / D.FREQUENCY - T) * D.FREQUENCY * 86400),
            'wheel_advance_per_period_deg': float(phi_step / DEG),
            'lift_angle_deg': {'counter_clockwise_swing': float(lift_ccw), 'clockwise_swing': float(lift_cw)},
            'fork_travel_deg': float((psi.max() - psi.min()) / DEG),
            'recoil_during_unlocking_deg': float(recoil),
            'drop_deg': {'after_entry_impulse': float(drop_entry), 'after_exit_impulse': float(drop_exit)},
            'drop_duration_ms': {'after_entry_impulse': float(drop_entry_ms), 'after_exit_impulse': float(drop_exit_ms)},
            'beat_error_ms': float(abs((seg[c0, 0] - seg[b0, 0]) - T / 2) * 1e3),
        },
    }
    report['balance']['inertia_mg_cm2'] = inertia * 1e10
    json.dump(report, open(OUT / 'report.json', 'w'), indent=1, default=float)
    s = report['simulation']
    print(json.dumps({k: s[k] for k in ('amplitude_deg', 'period_s', 'rate_before_regulation_s_per_day',
                                        'rate_after_regulation_s_per_day', 'wheel_advance_per_period_deg',
                                        'lift_angle_deg', 'fork_travel_deg', 'recoil_during_unlocking_deg',
                                        'drop_deg', 'drop_duration_ms', 'beat_error_ms')}, indent=1))
    print('inertia mg cm2', report['balance']['inertia_mg_cm2'], 'hairspring thickness for 4 Hz (mm)', thickness,
          'stiffness ratio', stiffness_ratio)


if __name__ == '__main__':
    main()
