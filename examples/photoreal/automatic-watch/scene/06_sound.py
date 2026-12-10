"""Build the soundtrack for one voice: voiceover, and under it the watch itself.

usage: 06_sound.py [--voice brian]

Every mechanical sound is triggered by the same solved motion that drives the picture:
  ticks      the simulated escapement's impacts (generated/sim/events.json), with recorded
             ticks of a real 28,800 vph watch laid on them at real speed;
  rotor      a close recording of a small ball bearing spinning, its level and pitch
             following the rotor's speed in the picture;
  claws      a small click each time the idle claw drops over a tooth of the pawl wheel,
             and a deeper one each time the click drops behind a ratchet tooth; in the
             time-lapse these run together into a ratcheting whirr;
  slip       the bridle letting go, synthesised.
The voice is placed from its timestamps with the pauses of scene/edit.py, the mechanism is
ducked under it, and the mix is brought to -14 LUFS with a true-peak ceiling of -1 dB.
Writes generated/audio/mix_<voice>.wav (48 kHz stereo) and report_<voice>.json.
"""
import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np
import scipy.signal as sg

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scene'))
from watch import design as D, auto
from watch.film import Film, FPS
import shots as shot_table
import edit

SR = 48000
OUT = ROOT / 'generated' / 'audio'
rng = np.random.default_rng(23)
TARGET_LUFS = -14.0

MODES = {
    'pin': [(5200, 1.1, 1.0), (7900, 0.8, 0.7), (11300, 0.5, 0.4), (2300, 2.2, 0.25)],
    'stone': [(4100, 1.6, 1.0), (6300, 1.1, 0.8), (9400, 0.7, 0.5), (12800, 0.45, 0.3), (1500, 3.5, 0.30), (2600, 2.4, 0.22)],
    'bank': [(3100, 2.2, 1.0), (4700, 1.5, 0.7), (7600, 0.9, 0.4), (1900, 3.0, 0.25)],
}
PAN = {'pin': 0.18, 'stone': -0.14, 'bank': -0.02}
# level of the mechanism under each shot (dB, before ducking): ticks, rotor, claws
LEVELS = {
    'a_wrist': dict(tick=-30, rotor=-7, claw=-16, whoosh=-12),
    'b1_rotor': dict(tick=-26, rotor=-8, claw=-14),
    'b2_gravity': dict(tick=-28, rotor=-7, claw=-14),
    'c1_drive': dict(tick=-28, rotor=-10, claw=-9),
    'c2_hooks': dict(tick=-30, rotor=-14, claw=-5),
    'c3_oneway': dict(tick=-30, rotor=-11, claw=-6),
    'd1_coil': dict(tick=-30, rotor=-12, claw=-8),
    'd2_day': dict(tick=-60, rotor=-14, claw=-9),
    'd3_slip': dict(tick=-60, rotor=-16, claw=-10),
    'e1_train': dict(tick=-14, rotor=-60, claw=-60),
    'e2_tick': dict(tick=-5, rotor=-60, claw=-60),
    'e3_hands': dict(tick=-9, rotor=-60, claw=-60),
}


# how far under the voice (dB RMS, before ducking) the mechanism sits in each shot
BELOW_VOICE = {'a_wrist': 9.0, 'd2_day': 10.0, 'e2_tick': 6.0, 'e3_hands': 5.0}


def db(x):
    return 10 ** (x / 20.0)


def decode(path, sr=SR):
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', str(path), '-ac', '1', '-ar', str(sr), '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype='<f4').astype(np.float64)


def asset(name):
    return decode(ROOT / 'assets' / 'audio' / (name + '.mp3'))


def impact(kind, strength, pitch):
    """One knock of the escapement: decaying modes plus a very short noise transient."""
    pitch = max(pitch, 0.07)
    stretch = pitch ** -1.15
    length = int(SR * 0.012 * stretch * 4)
    t = np.arange(length) / SR
    out = np.zeros(length)
    for f, decay_ms, amp in MODES[kind]:
        f = f * pitch * (1 + rng.normal(0, 0.012))
        out += amp * np.exp(-t / (decay_ms * 1e-3 * stretch)) * np.sin(2 * np.pi * f * t + rng.uniform(0, 0.6))
    n = max(8, int(SR * 0.0004 * stretch))
    out[:n] += 0.5 * rng.normal(0, 1, n) * np.hanning(n)
    attack = max(2, int(SR * 0.00008 * stretch))
    out[:attack] *= np.linspace(0, 1, attack)
    return out * strength * (0.38 + 0.95 * (1 - pitch))


def add(buf, at, mono, pan=0.0, gain=1.0):
    i = int(round(at * SR))
    if i >= buf.shape[0] or i + len(mono) <= 0:
        return
    a, b = max(i, 0), min(i + len(mono), buf.shape[0])
    seg = mono[a - i:b - i] * gain
    buf[a:b, 0] += seg * np.cos((pan + 1) * np.pi / 4)
    buf[a:b, 1] += seg * np.sin((pan + 1) * np.pi / 4)


def cluster(events):
    """Merge contact chatter closer than 0.12 ms into one impact per kind."""
    out = []
    for e in sorted(events, key=lambda e: e['t']):
        kind = 'pin' if e['kind'] == 0 else ('stone' if e['kind'] in (1, 2) else 'bank')
        strength = 0.42 if kind == 'pin' else (min(1.0, e['speed'] / 55.0) if kind == 'stone' else 0.75 * min(1.0, e['speed'] / 28.0))
        if out and out[-1][1] == kind and e['t'] - out[-1][0] < 0.00012:
            if strength > out[-1][2]:
                out[-1] = (out[-1][0], kind, strength)
            continue
        out.append((e['t'], kind, strength))
    result, last_pin = [], -1.0
    for t, kind, strength in out:
        if kind == 'pin':
            if t - last_pin < 0.02:
                last_pin = t
                continue
            last_pin = t
        if strength > 0.04:
            result.append((t, kind, strength ** 0.8))
    return result


def grains(x, min_gap=0.045, pre=0.003, post=0.06, top=60):
    """Cut individual clicks out of a recording by envelope peaks."""
    env = np.sqrt(sg.convolve(x * x, np.ones(64) / 64, mode='same'))
    peaks, props = sg.find_peaks(env, height=np.percentile(env, 99) * 0.45, distance=int(min_gap * SR))
    order = np.argsort(props['peak_heights'])[::-1][:top]
    out = []
    for p in peaks[order]:
        a, b = p - int(pre * SR), p + int(post * SR)
        if a < 0 or b > len(x):
            continue
        g = x[a:b].copy()
        g *= np.concatenate([np.linspace(0, 1, 48), np.ones(len(g) - 48 - 960), np.linspace(1, 0, 960)])
        out.append(g / np.abs(g).max())
    return out


def real_ticks(x, count=48):
    """Whole ticks cut from the 28,800 vph recording, aligned on their onset."""
    env = np.sqrt(sg.convolve(x * x, np.ones(24) / 24, mode='same'))
    smooth = sg.convolve(env, np.ones(480) / 480, mode='same')
    peaks, _ = sg.find_peaks(smooth, distance=int(0.1 * SR), height=np.percentile(env, 95) * 0.3)
    out = []
    for p in peaks[5:5 + count * 2]:
        a = p - int(0.02 * SR)
        seg = env[a:a + int(0.04 * SR)]
        onset = a + int(np.argmax(seg > 0.2 * seg.max()))
        s0 = onset - int(0.001 * SR)
        g = x[s0:s0 + int(0.016 * SR)].copy()
        if len(g) < int(0.016 * SR):
            continue
        g *= np.concatenate([np.linspace(0, 1, 24), np.ones(len(g) - 24 - 240), np.linspace(1, 0, 240)])
        out.append(g / np.abs(g).max())
    return out[:count]


def bearing_bed(x):
    """A steady whirr from the spin-down recording: level evened out, a few seconds long."""
    seg = x[int(1.0 * SR):int(21.0 * SR)]
    env = np.sqrt(sg.convolve(seg * seg, np.ones(4800) / 4800, mode='same')) + 1e-6
    flat = seg / env
    sos = sg.butter(2, [700, 15000], btype='band', fs=SR, output='sos')
    flat = sg.sosfilt(sos, flat)
    return flat / np.sqrt(np.mean(flat ** 2))


def varispeed(src, rate, start=0.0):
    """Read src at a varying rate (samples per sample), looping."""
    pos = (start + np.cumsum(rate)) % (len(src) - 2)
    i = pos.astype(int)
    f = pos - i
    return src[i] * (1 - f) + src[i + 1] * f


def slip_sound(stretch=1.0):
    """The bridle letting go: a scrape of spring steel on the barrel wall and the stop in the next notch."""
    n = int(SR * 0.16 * stretch)
    t = np.arange(n) / SR
    noise = rng.normal(0, 1, n)
    out = np.zeros(n)
    for f0, q, amp in ((2600, 9, 1.0), (4300, 12, 0.6), (1250, 6, 0.5)):
        f = f0 / stretch ** 0.6
        sos = sg.butter(2, [f * (1 - 0.5 / q), f * (1 + 0.5 / q)], btype='band', fs=SR, output='sos')
        out += amp * sg.sosfilt(sos, noise)
    env = np.minimum(t / (0.004 * stretch), 1) * np.exp(-t / (0.045 * stretch))
    out *= env * 3.0
    # the stop
    m = int(SR * 0.05 * stretch ** 0.5)
    tm = np.arange(m) / SR
    thunk = np.sin(2 * np.pi * (520 / stretch ** 0.4) * tm) * np.exp(-tm / 0.012) + 0.6 * np.sin(2 * np.pi * (3100 / stretch ** 0.4) * tm) * np.exp(-tm / 0.004)
    at = int(n * 0.72)
    out[at:at + m] += thunk[:max(0, min(m, n - at))] * 1.4
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--voice', default='brian')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    voice = edit.Voice(ROOT, args.voice)
    index = json.load(open(ROOT / 'generated' / 'film' / 'shots.json'))
    cut, notes, total_frames = edit.plan(ROOT, voice, index)
    total = total_frames / FPS
    film = Film(ROOT)
    by_name = {s['name']: s for s in shot_table.FILM}
    cyc = np.load(ROOT / 'generated' / 'sim' / 'cycle.npz')
    period = float(cyc['period'])
    events = cluster(film.cycle.events)
    n_total = int(total * SR) + SR
    mech = np.zeros((n_total, 2))

    tick_bank = real_ticks(asset('watch-ticking-contact-mic'))
    bite = grains(asset('stopwatch-winding'))
    body = grains(asset('pocket-watch-ticking-and-winding')[int(74.5 * SR):int(90 * SR)], min_gap=0.04)
    fine = grains(asset('micrometer-clicking'), min_gap=0.03, post=0.03, top=40)
    whirr = bearing_bed(asset('spinner-close'))
    g_lev = auto.lever_geometry()
    ratchet_pitch = 2 * np.pi / D.WINDING['ratchet']
    report = []

    for c in cut:
        name = c['name']
        shot = by_name[name]
        lev = LEVELS[name]
        dur = c['count'] / FPS
        buf = np.zeros((int(dur * SR) + SR, 2))
        # scene time of every audio-rate control sample
        ctl = np.arange(0, dur, 1 / 1000.0)
        scene_frame = np.interp(ctl * FPS, np.arange(c['count']), c['source'])
        scene_t = scene_frame / FPS
        # the shot's motion on a fine scene-time grid from its start
        grid = np.arange(0, shot['frames'] / FPS + 0.05, 1 / 960.0)
        ch = film.channels(shot, grid)
        tau = np.interp(scene_t, grid, ch['tau'])
        rate = np.gradient(tau, ctl)
        to_film = lambda st: np.interp(st, scene_t, ctl)           # scene time -> seconds into this shot
        inside = lambda st: (st >= scene_t[0]) & (st <= scene_t[-1])

        # ---- ticks
        n_tick = 0
        if lev['tick'] > -50 and rate.max() < 6:
            tb = np.zeros_like(buf)
            for k in range(int(np.floor(tau[0] / period)) - 1, int(np.ceil(tau[-1] / period)) + 1):
                seen = set()
                for te, kind, strength in events:
                    tau_e = k * period + te
                    if not (tau[0] <= tau_e <= tau[-1]):
                        continue
                    at = float(np.interp(tau_e, tau, ctl))
                    r = float(np.interp(at, ctl, rate))
                    add(tb, at, impact(kind, strength, min(1.0, r ** 0.30)), PAN[kind] + rng.normal(0, 0.03))
                    n_tick += 1
                    beat = int(te > period / 2)
                    if r > 0.5 and kind == 'pin' and beat not in seen:
                        seen.add(beat)
                        add(tb, at - 0.001, tick_bank[rng.integers(len(tick_bank))], 0.05, 0.16)
            buf += tb * db(lev['tick'] + 12)

        # ---- rotor on its bearing
        n = int(dur * SR)
        ta = np.arange(n) / SR
        rotor = np.interp(scene_t, grid, ch['rotor'])
        speed = np.abs(np.gradient(rotor, ctl))                   # rad per film second
        speed = sg.savgol_filter(speed, 61, 2) if len(speed) > 61 else speed
        speed_a = np.clip(np.interp(ta, ctl, speed), 0, None)
        if lev['rotor'] > -50:
            level = np.clip(speed_a / 7.0, 0, 1.6) ** 0.8
            pitch = 0.40 + 0.22 * np.clip(speed_a / 9.0, 0, 2.0)
            wl = varispeed(whirr, pitch, 0.0) * level
            wr = varispeed(whirr, pitch * 1.003, 5.3 * SR) * level
            gain = db(lev['rotor'] - 14)
            buf[:n, 0] += wl * gain
            buf[:n, 1] += wr * gain

        # ---- claws on the pawl wheel, click on the ratchet
        n_claw = n_ratchet = 0
        if lev['claw'] > -50:
            teeth = ch['advance'] / g_lev['pitch']
            steps = grid[1:][np.diff(np.floor(np.maximum.accumulate(teeth) + 0.35)) > 0]
            steps = steps[inside(steps)]
            at = to_film(steps)
            gain = db(lev['claw'])
            if len(at) and len(at) / dur > 45:
                # time-lapse: too many to place one by one; a ratcheting whirr of the same grains
                density = np.interp(ta, at[:-1], 1.0 / np.maximum(np.diff(at), 1e-4)) if len(at) > 2 else np.zeros(n)
                count = int(dur * 120)
                when = np.sort(rng.uniform(0, dur, count))
                keep = rng.uniform(0, 1, count) < np.clip(np.interp(when, ta, density) / 120.0, 0.08, 1.0)
                for w_ in when[keep]:
                    add(buf, w_, fine[rng.integers(len(fine))], rng.uniform(-0.3, 0.3), gain * 0.22)
                n_claw = len(at)
            else:
                last = -1.0
                for w_ in at:
                    if w_ - last < 0.012:
                        continue
                    last = w_
                    add(buf, w_, fine[rng.integers(len(fine))], 0.12 + rng.normal(0, 0.05), gain * 0.55)
                    add(buf, w_, bite[rng.integers(len(bite))], 0.10, gain * 0.16)
                    n_claw += 1
            # the click on the ratchet wheel
            turned = -(ch['wind'] - ch['wind'][0]) / ratchet_pitch
            drops = grid[1:][np.diff(np.floor(np.maximum.accumulate(turned) + 0.06)) > 0]
            drops = drops[inside(drops)]
            atd = to_film(drops)
            last = -1.0
            for w_ in atd:
                if w_ - last < 0.05:
                    continue
                last = w_
                lv = gain * (0.8 if len(atd) / dur < 6 else 0.4)
                add(buf, w_, body[rng.integers(len(body))], -0.22, lv)
                add(buf, w_, bite[rng.integers(len(bite))], -0.18, lv * 0.4)
                n_ratchet += 1

        # ---- the bridle slipping
        n_slip = 0
        s = ch['slip']
        starts = grid[1:][(np.diff((s > np.floor(s + 1e-9) + 1e-3).astype(int)) > 0)]
        for st in starts[inside(starts)]:
            w_ = float(to_film(st))
            r = float(np.interp(w_, ctl, rate))
            stretch = float(np.clip(0.03 / max(r, 1e-3) / 0.16, 1.0, 5.0)) if r < 0.3 else 1.0
            add(buf, w_, slip_sound(stretch), -0.25, db(-3))
            n_slip += 1

        # ---- air past the wrist
        if 'whoosh' in lev:
            pos, quat = film.watch_pose(shot, grid)
            vel = np.linalg.norm(np.gradient(pos, grid, axis=0), axis=1) / 1000.0       # m/s
            v = np.interp(ta, ctl, np.interp(scene_t, grid, vel))
            sos = sg.butter(2, [180, 900], btype='band', fs=SR, output='sos')
            air = sg.sosfilt(sos, rng.normal(0, 1, n)) * np.clip(v / 2.5, 0, 1.5) ** 1.6
            buf[:n, 0] += air * db(lev['whoosh'])
            buf[:n, 1] += np.roll(air, 211) * db(lev['whoosh'])

        fade = int(0.015 * SR)
        buf[:fade] *= np.linspace(0, 1, fade)[:, None]
        buf[n - fade:n] *= np.linspace(1, 0, fade)[:, None]
        buf[n:] = 0
        i0 = int(c['start'] / FPS * SR)
        m = min(len(buf), n_total - i0)
        mech[i0:i0 + m] += buf[:m]
        report.append(dict(shot=name, start_s=round(c['start'] / FPS, 3), seconds=round(dur, 3), tick_impacts=n_tick, claw_clicks=n_claw,
                           ratchet_clicks=n_ratchet, slips=n_slip, slowest_rate=float(rate.min()), fastest_rate=float(rate.max())))

    # ---- voice
    vo_src = decode(voice.path)
    vo = np.zeros(n_total)
    for a, b, film_start in voice.segments():
        seg = vo_src[int(a * SR):int(b * SR)].copy()
        if len(seg) < 200:
            continue
        seg[:96] *= np.linspace(0, 1, 96)
        seg[-96:] *= np.linspace(1, 0, 96)
        i0 = int((film_start + (0 if a == 0 else 0.0)) * SR)
        i0 = int(round(voice.film_time(a + 1e-6) * SR)) - 0
        vo[i0:i0 + len(seg)] += seg[:max(0, n_total - i0)]
    sos = sg.butter(2, 70, btype='high', fs=SR, output='sos')
    vo = sg.sosfilt(sos, vo)
    vo *= 0.5 / max(np.abs(vo).max(), 1e-9)

    # ---- duck the mechanism under the voice
    env = np.sqrt(sg.sosfilt(sg.butter(1, 6, fs=SR, output='sos'), vo * vo).clip(0))
    env = np.maximum.reduce([env, np.roll(env, -int(0.12 * SR))])           # open a little ahead of each phrase
    speaking = np.clip(env / (0.03 + 1e-9), 0, 1)
    speaking = sg.sosfilt(sg.butter(1, 3, fs=SR, output='sos'), speaking).clip(0, 1)
    # ---- balance: bring each shot's mechanism to a set level under the voice, so that it is
    # always there and never in the way (measured, since nobody is listening while this runs)
    rms = lambda x: 20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9)
    voice_db = rms(vo[speaking > 0.5])
    trim = np.ones(n_total)
    for r in report:
        a, b = int(r['start_s'] * SR), min(int((r['start_s'] + r['seconds']) * SR), n_total)
        want = voice_db - BELOW_VOICE.get(r['shot'], 11.0)
        g = float(np.clip(want - rms(mech[a:b]), -10.0, 16.0))
        r['trim_db'] = round(g, 1)
        trim[a:b] = db(g)
    trim = sg.sosfiltfilt(sg.butter(1, 12, fs=SR, output='sos'), trim)
    mech *= trim[:, None]
    duck = 1.0 - speaking * (1.0 - db(-5.0))
    mech *= duck[:, None]
    # a very quiet room so gaps are not digital silence
    floor = sg.sosfilt(sg.butter(1, 400, fs=SR, output='sos'), rng.normal(0, 1, n_total)) * 0.0015
    mech_stem = mech
    mix = mech_stem + floor[:, None]
    mix[:, 0] += vo
    mix[:, 1] += vo
    mix = mix[:int(total * SR)]
    edge = int(0.25 * SR)
    mix[:edge] *= np.linspace(0, 1, edge)[:, None]
    tail = int(1.0 * SR)
    mix[-tail:] *= np.linspace(1, 0, tail)[:, None]

    # ---- loudness: -14 LUFS integrated, ceiling -1 dBTP
    import pyloudnorm
    import soundfile as sf
    meter = pyloudnorm.Meter(SR)
    out_path = OUT / f'mix_{args.voice}.wav'
    raw_path = OUT / f'mix_{args.voice}_raw.wav'
    gain = 1.0
    for _ in range(4):
        sf.write(raw_path, np.clip(mix * gain, -4, 4), SR, subtype='FLOAT')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(raw_path), '-af',
                        'alimiter=limit=0.76:attack=2:release=60:level=false', '-ar', str(SR), '-c:a', 'pcm_s24le', str(out_path)], check=True)
        y, _sr = sf.read(out_path)
        lufs = meter.integrated_loudness(y)
        if abs(lufs - TARGET_LUFS) < 0.15:
            break
        gain *= db(TARGET_LUFS - lufs)
    over = sg.resample_poly(y, 4, 1, axis=0)
    true_peak = 20 * np.log10(np.abs(over).max())
    vo_only = np.stack([vo, vo], -1)[:len(y)] * gain
    voice_lufs = meter.integrated_loudness(vo_only)
    raw_path.unlink()
    # how loud the mechanism is under the voice, shot by shot (dB RMS after the master gain)
    for r in report:
        a, b = int(r['start_s'] * SR), int((r['start_s'] + r['seconds']) * SR)
        r['mechanism_db'] = round(float(rms(mech_stem[a:b] * gain)), 1)
        r['voice_db'] = round(float(rms(vo[a:b] * gain)), 1)
    json.dump(dict(voice=args.voice, seconds=total, integrated_lufs=float(lufs), true_peak_db=float(true_peak), voice_alone_lufs=float(voice_lufs),
                   notes=notes, shots=report), open(OUT / f'report_{args.voice}.json', 'w'), indent=1)
    for r in report:
        print({k: r[k] for k in ('shot', 'tick_impacts', 'claw_clicks', 'ratchet_clicks', 'slips', 'trim_db', 'mechanism_db', 'voice_db')})
    print(f'wrote {out_path}: {total:.2f} s, {lufs:.1f} LUFS integrated, true peak {true_peak:.1f} dB, voice alone {voice_lufs:.1f} LUFS')


if __name__ == '__main__':
    main()
