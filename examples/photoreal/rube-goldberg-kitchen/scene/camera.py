"""One continuous Steadicam-style walk that leads the action, built from the take itself.
The look point is the smoothed position of whichever chain piece is 'live'; the operator's position is a
spline through a few floor marks tied to chain events; pan/tilt are low-passed and checked against
human limits (deg/s, deg/s^2, walking pace, level horizon)."""
import json, math, sys
from pathlib import Path
import numpy as np
from read_take import read_take
from phys import Machine

CHAIN = (['apple'] + [f'book{i:02d}' for i in range(17)] + ['orange0'] + [f'thing{i}' for i in range(6)] + ['melon'] +
         [f'floorbox{i}' for i in range(4)] + [f'stepboard{i}' for i in (1, 2, 3)] + ['pin'])
FPS = 24
RATE = 120


def events(data, thresh=0.15):
    ev = {}
    for n in CHAIN:
        d = data[n]
        sp = np.linalg.norm(d['vel'], axis=1)
        i = np.flatnonzero(sp > thresh)
        ev[n] = float(d['times'][i[0]]) if len(i) else None
    return ev


def smooth(x, sigma_s, rate=RATE):
    n = int(4 * sigma_s * rate)
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / (sigma_s * rate)) ** 2)
    k /= k.sum()
    pad = np.pad(x, ((n, n), (0, 0)), mode='edge')
    return np.stack([np.convolve(pad[:, c], k, mode='valid') for c in range(x.shape[1])], axis=1)


def pchip(tk, vk, t):
    """Monotone cubic through keys (no overshoot), vector valued."""
    tk = np.asarray(tk, float); vk = np.asarray(vk, float)
    h = np.diff(tk); d = np.diff(vk, axis=0) / h[:, None]
    m = np.zeros_like(vk)
    for k in range(1, len(tk) - 1):
        ok = d[k - 1] * d[k] > 0
        w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
        m[k, ok] = (w1 + w2) / (w1 / d[k - 1, ok] + w2 / d[k, ok])
    i = np.clip(np.searchsorted(tk, t, side='right') - 1, 0, len(tk) - 2)
    u = ((t - tk[i]) / h[i])[:, None]
    hh = h[i][:, None]
    return ((2 * u ** 3 - 3 * u ** 2 + 1) * vk[i] + (u ** 3 - 2 * u ** 2 + u) * hh * m[i] +
            (-2 * u ** 3 + 3 * u ** 2) * vk[i + 1] + (u ** 3 - u ** 2) * hh * m[i + 1])


def design(stem, pre=0.0, hold=2.6, lens=26.0, tests=(), max_rate=17.0):
    """Returns dict with tracks (film clock, starting `pre` seconds before the sim's t=0 ... see offset)."""
    data, _ = read_take(stem)
    m = Machine(tests)
    ev = events(data)
    missing = [n for n in CHAIN if ev[n] is None]
    times = data['apple']['times']
    t_end_sim = ev['pin'] + 2.6 + hold if ev['pin'] else times[-1]
    t_end_sim = min(t_end_sim, times[-1])
    clock = np.arange(0, int(round(t_end_sim * RATE)) + 1) / RATE       # sim seconds
    # --- live piece -> look point
    order = [(ev[n], n) for n in CHAIN if ev[n] is not None]
    look = np.zeros((len(clock), 3))
    bowl = np.array(m.marks['bowl'])
    for k, t in enumerate(clock):
        live = 'apple'
        for te, n in order:
            if te <= t + 0.30:          # lead the action by a third of a second
                live = n
        d = data[live]
        i = min(int(round(t * 480)), len(d['times']) - 1)
        p = d['pos'][i].astype(float)
        if live == 'pin' and t > ev['pin'] + 0.35:
            p = bowl
        look[k] = p
    look[:, 1] = np.clip(look[:, 1], 0.05, 1.3)
    look = smooth(look, 0.55)
    # --- operator's floor marks tied to events: offset from where the action is at that moment
    def E(n, fallback):
        return ev[n] if ev.get(n) is not None else fallback
    def at(t):
        return look[min(int(round(t * RATE)), len(look) - 1)]
    t_pin = E('pin', 10.6)
    # Floor marks (x, height, z). v2: closer to the book run (walking with the wave), back out for the corner,
    # west with the melon, then on past the stool steps and round to the bowl side of the table, so the pour
    # and the full bowl are seen from beside and above the bowl with nothing in front of it.
    TF = m.TF
    side_a = TF.p(1.00, 0.62, 1.30)
    side_b = TF.p(0.86, 0.50, 1.22)
    marks = [
        (0.0, (-1.05, 1.40, -0.62)),
        (E('book16', 3.4), (0.35, 1.40, -0.55)),
        (E('thing0', 5.7), (0.58, 1.40, -0.72)),
        (E('melon', 7.3) + 0.2, (0.40, 1.38, -0.80)),
        (E('floorbox0', 9.5) - 0.9, (-0.05, 1.22, -0.45)),
        (E('floorbox0', 9.5), (-0.42, 1.18, -0.05)),
        (E('stepboard2', 10.4), (-0.72, 1.24, 0.50)),
        (t_pin + 0.45, (side_a[0] + 0.10, 1.30, side_a[2] - 0.24)),
        (t_pin + 1.35, (side_a[0], side_a[1], side_a[2])),
        (t_end_sim, (side_b[0], side_b[1], side_b[2])),
    ]
    tk = [a for a, _ in marks]; vk = [b for _, b in marks]
    for a, b in zip(tk, tk[1:]):
        assert b > a + 0.2, ('marks out of order', tk)
    pos = smooth(pchip(tk, vk, clock), 0.45)
    # --- pan/tilt: the smoothest pan that keeps the live piece inside a band around frame centre
    d = look - pos
    yaw_t = np.unwrap(np.arctan2(d[:, 0], -d[:, 2]))
    pitch_t = np.arctan2(-d[:, 1], np.hypot(d[:, 0], d[:, 2]))
    hfov = 2 * math.atan(18 / lens)
    tol = np.full(len(clock), 0.42 * hfov / 2)
    ease = np.clip(np.minimum(clock / 1.5, (clock[-1] - clock) / 3.0), 0, 1)
    tol = tol * (0.25 + 0.75 * ease)            # compose tightly at the start and on the payoff
    yaw = smooth(yaw_t[:, None], 0.5)[:, 0]
    lim = math.radians(max_rate) / RATE
    for it in range(400):
        yaw = smooth(yaw[:, None], 0.35)[:, 0]
        yaw = np.clip(yaw, yaw_t - tol, yaw_t + tol)
    yaw = smooth(yaw[:, None], 0.3)[:, 0]
    for _ in range(40):                 # last resort if a stretch still pans too fast
        if np.abs(np.diff(yaw)).max() <= lim:
            break
        yaw = smooth(yaw[:, None], 0.25)[:, 0]
    pitch = smooth(pitch_t[:, None], 0.6)[:, 0]
    # restrained handheld: a few millimetres and a fraction of a degree, well under 1 Hz
    ph = np.array([0.3, 1.7, 4.1])
    drift = lambda f, a, p: a * np.sin(2 * np.pi * f * clock + p)
    yaw = yaw + np.radians(drift(0.23, 0.12, ph[0]) + drift(0.41, 0.06, ph[1]))
    pitch = pitch + np.radians(drift(0.19, 0.09, ph[2]) + drift(0.37, 0.05, ph[0]))
    pos = pos + np.column_stack([drift(0.21, 0.004, ph[1]), drift(0.43, 0.003, ph[2]), drift(0.17, 0.004, ph[0])])
    fwd = np.column_stack([np.sin(yaw) * np.cos(pitch), -np.sin(pitch), -np.cos(yaw) * np.cos(pitch)])
    aim = pos + fwd * 2.0
    focus_d = np.clip(np.einsum('ij,ij->i', look - pos, fwd), 0.5, 4.0)
    focus = pos + fwd * smooth(focus_d[:, None], 0.4)[:, 0][:, None]
    # --- how well the live piece stays in frame
    vfov = 2 * math.atan(18 * 9 / 16 / lens)
    rel = look - pos
    right = np.column_stack([np.cos(yaw), np.zeros_like(yaw), np.sin(yaw)])
    upv = np.cross(right, fwd)
    xs = np.einsum('ij,ij->i', rel, right) / np.einsum('ij,ij->i', rel, fwd) / math.tan(hfov / 2)
    ys = np.einsum('ij,ij->i', rel, upv) / np.einsum('ij,ij->i', rel, fwd) / math.tan(vfov / 2)
    w = np.degrees(np.diff(np.column_stack([yaw, pitch]), axis=0)) * RATE
    acc = np.diff(w, axis=0) * RATE
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=1) * RATE
    metrics = dict(
        duration_s=float(pre + clock[-1]), pre_roll_s=pre,
        pan_peak_deg_s=float(np.abs(w[:, 0]).max()), tilt_peak_deg_s=float(np.abs(w[:, 1]).max()),
        pan_accel_peak_deg_s2=float(np.abs(acc[:, 0]).max()), tilt_accel_peak_deg_s2=float(np.abs(acc[:, 1]).max()),
        walk_peak_m_s=float(speed.max()), walk_mean_m_s=float(speed.mean()),
        pan_travel_deg=float(np.degrees(yaw[-1] - yaw[0])), roll_deg=0.0,
        height_range_m=[float(pos[:, 1].min()), float(pos[:, 1].max())],
        subject_offset_peak=[float(np.abs(xs).max()), float(np.abs(ys).max())],
        lens_mm=lens, missing_events=missing)
    return dict(clock=clock, pos=pos, aim=aim, focus=focus, look=look, ev=ev, metrics=metrics, pre=pre, lens=lens,
                yaw=yaw, pitch=pitch)


def apply(scene, cam, fstop=4.0, name='walk'):
    """Adds the camera, its aim and focus nodes and their tracks. Film time = sim time + pre (sim is held
    at its first state during the pre-roll by offsetting... the caller handles the take's clock)."""
    pre = cam['pre']
    step = RATE // 48
    t = cam['clock'][::step]
    def keys(arr):
        ks = [[0.0, arr[0].tolist()]] if pre > 0 else []
        ks += [[float(tt + pre), v] for tt, v in zip(t, arr[::step].tolist())]
        return ks
    nodes = scene['nodes']
    nodes[:] = [n for n in nodes if n.get('name') not in (name, name + ' aim', name + ' focus')]
    nodes.append(dict(type='node', name=name + ' aim', translation=cam['aim'][0].tolist()))
    nodes.append(dict(type='node', name=name + ' focus', translation=cam['focus'][0].tolist()))
    nodes.append(dict(type='camera', name=name, translation=cam['pos'][0].tolist(), target=name + ' aim',
                      focus_object=name + ' focus',
                      material=dict(program='std/camera', inputs=dict(lens=cam['lens'], use_dof=True, aperture_fstop=fstop))))
    tracks = [dict(path=['nodes', name, 'translation'], keys=keys(cam['pos'])),
              dict(path=['nodes', name + ' aim', 'translation'], keys=keys(cam['aim'])),
              dict(path=['nodes', name + ' focus', 'translation'], keys=keys(cam['focus']))]
    scene.setdefault('animation', []).append(dict(tracks=tracks))
    scene['render']['camera'] = name
    scene['render']['duration'] = round(cam['metrics']['duration_s'] * FPS) / FPS


if __name__ == '__main__':
    stem = sys.argv[1]
    cam = design(stem, tests=sys.argv[2].split(',') if len(sys.argv) > 2 else ())
    print(json.dumps(cam['metrics'], indent=1))
    print({k: (round(v, 2) if v is not None else None) for k, v in cam['ev'].items() if not k.startswith('book') or k in ('book00', 'book16')})
