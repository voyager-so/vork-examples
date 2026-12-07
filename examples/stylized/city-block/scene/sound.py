"""The soundtrack, read from the take: 48 kHz stereo, written to generated/mix.wav.

    python scene/sound.py

The take stores every body's position, rotation and velocity at each of its 480 ticks a second. A jump in
a body's velocity that gravity doesn't explain is an impact; its size (mass times the jump) sets the
loudness, the body's tag picks the voice (iron ball, steel, car metal, concrete or brick) and its X sets
the pan. Windows and neon signs click or pop when their block has moved as far as the shaders need to
switch them off. Take time is divided by the playback speed, so every sound lands on its frame.
Needs NumPy and generated/ from build.py.
"""
import json
import math
import struct
import wave
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "generated"
SR = 48000


def load_vtake_events(vtake_path: Path, meta_path: Path):
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    duration = float(meta["duration"])
    speed = float(meta.get("playback_speed", 0.28))
    gravity_y = float(meta.get("gravity_y", -9.81))
    body_tags = meta["body_tags"]
    body_masses = meta["body_masses"]
    body_init_pos = np.array(meta["body_init_pos"], dtype=np.float32)

    data = vtake_path.read_bytes()
    footer_off = struct.unpack("<Q", data[-16:-8])[0]
    footer = json.loads(data[footer_off:-16].decode("utf-8"))

    node_to_ids = {p["node"]: p["id"] for p in meta["pieces"]}

    # Read every second tick: 240 samples per take second, one every 14.9 ms of film
    step = 2
    dt_sim = step / 480.0
    max_sim_t = duration * speed
    max_tick = int(max_sim_t * 480.0) + 2

    impacts = []       # (t_video, impulse, category, x_pan, mass)
    blackouts = []     # (t_video, x_pan, is_neon)
    ball_roll = []     # (t_video, speed, y, x_pan)

    for node_name, ids in node_to_ids.items():
        samples = footer["outputs"].get(node_name)
        if not samples:
            continue
        n_inst = len(ids)
        tags = [body_tags[i] for i in ids]
        masses = np.array([body_masses[i] for i in ids], dtype=np.float32)
        init_p = body_init_pos[ids]
        is_window = [any(w in tg for w in ("_win_", "crane_cab", "lantern")) for tg in tags]
        is_neon = ["_neon" in tg and "plinth" not in tg for tg in tags]
        blacked = [False] * n_inst

        prev_v = None
        last_hit_t = [-1.0] * n_inst

        for tick in range(0, min(max_tick, len(samples)), step):
            rec = samples[tick]
            t_sim = tick / 480.0
            t_vid = t_sim / speed
            if t_vid > duration:
                break
            cols = {c["array"]["semantic"]: c["offset"] for c in rec["columns"]}
            v = np.frombuffer(data, dtype="<f4", count=n_inst * 3, offset=cols["velocity"]).reshape(n_inst, 3)
            pos = np.frombuffer(data, dtype="<f4", count=n_inst * 3, offset=cols["TRANSLATION"]).reshape(n_inst, 3)
            rot = np.frombuffer(data, dtype="<f4", count=n_inst * 4, offset=cols["ROTATION"]).reshape(n_inst, 4)

            if tags[0] == "wreck_ball":
                spd = float(np.linalg.norm(v[0]))
                ball_roll.append((t_vid, spd, float(pos[0, 1]), float(pos[0, 0])))

            # Detect window & neon power blackouts using exact shader settling margin
            for k in range(n_inst):
                if (is_window[k] or is_neon[k]) and not blacked[k]:
                    d = pos[k] - init_p[k]
                    horiz = float(math.hypot(float(d[0]), float(d[2])))
                    margin = 0.009 if is_neon[k] else 0.028
                    drop_ex = max(0.0, (-float(d[1])) - margin)
                    lift = max(0.0, float(d[1]))
                    qx, qy, qz, qw = rot[k]
                    tilt = max(0.0, 2.0 * float(qx * qx + qz * qz))
                    disturb = math.sqrt(horiz * horiz + drop_ex * drop_ex + lift * lift) + tilt * 0.25
                    if disturb > 0.015:
                        blacked[k] = True
                        blackouts.append((t_vid, float(pos[k, 0]), bool(is_neon[k])))

            if prev_v is not None:
                dv = v - prev_v
                dv[:, 1] -= gravity_y * dt_sim
                dv_mag = np.linalg.norm(dv, axis=1)
                for k in range(n_inst):
                    imp = float(masses[k] * dv_mag[k])
                    # Ignore tiny initial settling before ball leaves ramp (t_vid < 1.90s)
                    if t_vid >= 1.90 and dv_mag[k] > 0.45 and imp > 0.010 and (t_vid - last_hit_t[k]) > 0.060:
                        last_hit_t[k] = t_vid
                        tg = tags[k]
                        if tg == "wreck_ball":
                            cat = "iron"
                        elif "crane" in tg or "_fe_" in tg or "awning" in tg or "ant" in tg:
                            cat = "steel"
                        elif "car_" in tg or "hydrant" in tg or "trash" in tg or "mailbox" in tg:
                            cat = "car_metal"
                        elif "slab" in tg or "roof" in tg or "pent" in tg or "cap" in tg or "lintel" in tg:
                            cat = "concrete"
                        else:
                            cat = "brick"
                        impacts.append((t_vid, imp, cat, float(pos[k, 0]), float(masses[k])))
            prev_v = v.copy()

    impacts.sort(key=lambda x: x[0])
    blackouts.sort(key=lambda x: x[0])
    return duration, speed, impacts, blackouts, ball_roll


def pan_gains(x_world: float):
    p = max(-0.68, min(0.68, (x_world + 0.04) * 0.65))
    ang = (p + 1.0) * 0.25 * math.pi
    return math.cos(ang), math.sin(ang)


def add_stereo(buf, start_idx, mono, x_world, gain=1.0):
    n = len(mono)
    if start_idx >= len(buf) or start_idx + n <= 0:
        return
    s0 = max(0, start_idx)
    m0 = s0 - start_idx
    s1 = min(len(buf), start_idx + n)
    m1 = m0 + (s1 - s0)
    gl, gr = pan_gains(x_world)
    seg = mono[m0:m1] * gain
    buf[s0:s1, 0] += seg * gl
    buf[s0:s1, 1] += seg * gr


def bandpass(sig, f_lo, f_hi):
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(len(sig), 1.0 / SR)
    mask = ((freqs >= f_lo) & (freqs <= f_hi)).astype(np.float32)
    return np.fft.irfft(spec * mask, n=len(sig)).astype(np.float32)


def synth_brick(rng, dur=0.12, pitch_scale=1.0):
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    # Slow-motion pitched slightly deeper for heavier miniature mass
    ps = pitch_scale * 0.84
    crack = bandpass(noise, 780.0 * ps, 3600.0 * ps) * np.exp(-t / 0.0065)
    body = bandpass(noise, 200.0 * ps, 850.0 * ps) * np.exp(-t / 0.017)
    grit = bandpass(noise, 1500.0, 5600.0) * np.exp(-t / 0.028) * 0.35
    return (0.95 * crack + 0.90 * body + grit) * np.exp(-t / 0.038)


def synth_concrete(rng, dur=0.45, pitch_scale=1.0):
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    ps = pitch_scale * 0.82
    low_rumble = bandpass(noise, 28.0, 155.0 * ps) * np.exp(-t / 0.125) * 2.4
    mid_crunch = bandpass(noise, 150.0, 950.0 * ps) * np.exp(-t / 0.055) * 1.45
    high_grit = bandpass(noise, 1000.0, 4200.0) * np.exp(-t / 0.030) * 0.55
    sub = 0.72 * np.sin(2.0 * np.pi * (46.0 * ps) * t * np.exp(-t * 2.6)) * np.exp(-t / 0.095)
    return sub + low_rumble + mid_crunch + high_grit


def synth_steel(rng, dur=0.52, pitch_scale=1.0):
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    ps = pitch_scale * 0.82
    thud = bandpass(noise, 45.0, 230.0) * np.exp(-t / 0.115) * 2.0
    clank = bandpass(noise, 280.0 * ps, 1450.0 * ps) * np.exp(-t / 0.042) * 1.15
    zings = (
        0.16 * np.sin(2.0 * np.pi * 185.0 * ps * t) * np.exp(-t / 0.075)
        + 0.12 * np.sin(2.0 * np.pi * 480.0 * ps * t) * np.exp(-t / 0.048)
    )
    return thud + clank + zings


def synth_car_metal(rng, dur=0.22, pitch_scale=1.0):
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    dent = bandpass(noise, 140.0, 620.0 * pitch_scale) * np.exp(-t / 0.032) * 1.6
    rattle = bandpass(noise, 900.0, 3200.0) * np.exp(-t / 0.018) * 0.9
    return dent + rattle


def synth_iron(rng, dur=0.65):
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    sub = 1.25 * np.sin(2.0 * np.pi * 40.0 * t * np.exp(-t * 2.1)) * np.exp(-t / 0.16)
    punch = bandpass(noise, 28.0, 195.0) * np.exp(-t / 0.14) * 2.6
    snap = bandpass(noise, 350.0, 2200.0) * np.exp(-t / 0.020) * 1.15
    return sub + punch + snap


def synth_relay_snap(rng, is_neon=False):
    dur = 0.14 if is_neon else 0.055
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    click = bandpass(noise, 1400.0, 7500.0) * np.exp(-t / (0.008 if is_neon else 0.0035)) * 1.1
    thump = bandpass(noise, 160.0, 580.0) * np.exp(-t / 0.010) * 0.40
    if is_neon:
        # Distinctive glass-tube pop + damped 120Hz transformer arc sputter
        arc = (0.42 * np.sin(2.0 * np.pi * 120.0 * t) + 0.25 * np.sin(2.0 * np.pi * 360.0 * t)) * np.exp(-t / 0.035)
        glass = bandpass(noise, 2800.0, 9500.0) * np.exp(-t / 0.022) * 0.75
        return click + thump + arc + glass
    return click + thump


def main():
    vtake_path = OUT / "city-block.vtake"
    meta_path = OUT / "meta.json"
    duration, speed, impacts, blackouts, ball_roll = load_vtake_events(vtake_path, meta_path)
    print(f"Extracted {len(impacts)} physical impacts and {len(blackouts)} power-blackout events over {duration:.2f}s (speed={speed}x)")
    for cat in ("iron", "steel", "concrete", "car_metal", "brick"):
        ev = [e for e in impacts if e[2] == cat]
        if ev:
            pk = max(ev, key=lambda x: x[1])
            print(f"  {cat:10s}: {len(ev):5d} hits, first={ev[0][0]:.2f}s, peak_imp={pk[1]:.3f} at t={pk[0]:.2f}s")
    if blackouts:
        n_neon = sum(1 for b in blackouts if b[2])
        print(f"  blackout  : {len(blackouts):4d} ({n_neon} neon signs), first={blackouts[0][0]:.2f}s, last={blackouts[-1][0]:.2f}s")

    rng = np.random.default_rng(202609)
    n_samples = int(round(duration * SR))
    mix = np.zeros((n_samples, 2), dtype=np.float32)

    # 1. Street bed: filtered noise and a 60/120 Hz lamp and neon hum
    t_all = np.arange(n_samples, dtype=np.float32) / SR
    amb_l = rng.standard_normal(n_samples).astype(np.float32)
    amb_r = rng.standard_normal(n_samples).astype(np.float32)
    k_low = np.exp(-np.arange(180, dtype=np.float32) / 60.0)
    k_low /= k_low.sum()
    rumble_l = np.convolve(amb_l, k_low, mode="same")
    rumble_r = np.convolve(amb_r, k_low, mode="same")
    k_mid = np.exp(-np.arange(18, dtype=np.float32) / 5.0)
    k_mid /= k_mid.sum()
    rain_l = np.convolve(amb_l, k_mid, mode="same") - rumble_l
    rain_r = np.convolve(amb_r, k_mid, mode="same") - rumble_r
    hum = 0.0032 * np.sin(2.0 * np.pi * 60.0 * t_all) + 0.0020 * np.sin(2.0 * np.pi * 120.0 * t_all)
    mix[:, 0] += rumble_l * 0.044 + rain_l * 0.011 + hum
    mix[:, 1] += rumble_r * 0.044 + rain_r * 0.011 + hum

    # 2. The ball rolling down the steel ramp
    roll_env = np.zeros(n_samples, dtype=np.float32)
    for t_r, spd, y_r, x_r in ball_roll:
        if x_r < -0.74 and y_r > 0.20 and spd > 0.12:
            i0 = int(t_r * SR)
            i1 = min(n_samples, i0 + int(0.025 * SR))
            roll_env[i0:i1] = max(0.0, min(1.0, spd * 0.65))
    k_sm = np.ones(600, dtype=np.float32) / 600.0
    roll_env = np.convolve(roll_env, k_sm, mode="same")
    roll_noise = np.convolve(rng.standard_normal(n_samples).astype(np.float32),
                             np.exp(-np.arange(110, dtype=np.float32) / 34.0), mode="same")
    roll_noise /= (np.max(np.abs(roll_noise)) + 1e-6)
    roll_tone = 0.35 * np.sin(2.0 * np.pi * 76.0 * t_all) + 0.22 * np.sin(2.0 * np.pi * 124.0 * t_all)
    roll_sig = (roll_noise * 0.68 + roll_tone * 0.32) * roll_env * 0.25
    gl, gr = pan_gains(-0.95)
    mix[:, 0] += roll_sig * gl
    mix[:, 1] += roll_sig * gr

    # 3. Impacts: every iron, steel, concrete and car hit, and the 1,100 hardest brick hits
    hero_imp = [e for e in impacts if e[2] != "brick"]
    brick_imp = [e for e in impacts if e[2] == "brick"]
    if len(brick_imp) > 1100:
        brick_imp = sorted(sorted(brick_imp, key=lambda z: -z[1])[:1100], key=lambda z: z[0])
    chosen = sorted(hero_imp + brick_imp, key=lambda z: z[0])
    print(f"Synthesizing {len(chosen)} collision events ({len(hero_imp)} hero + {len(brick_imp)} bricks)...")

    for t_hit, imp, cat, x_w, mass in chosen:
        idx = int(t_hit * SR)
        ps = float(rng.uniform(0.84, 1.20))
        if cat == "iron":
            amp = min(1.0, 0.26 * math.sqrt(imp))
            if amp > 0.05:
                add_stereo(mix, idx, synth_iron(rng), x_w, gain=amp)
        elif cat == "steel":
            amp = min(0.85, 0.28 * math.sqrt(imp))
            if amp > 0.04:
                add_stereo(mix, idx, synth_steel(rng, pitch_scale=ps), x_w, gain=amp)
        elif cat == "concrete":
            amp = min(0.75, 0.34 * math.sqrt(imp))
            if amp > 0.035:
                add_stereo(mix, idx, synth_concrete(rng, pitch_scale=ps), x_w, gain=amp)
        elif cat == "car_metal":
            amp = min(0.65, 0.45 * math.sqrt(imp))
            if amp > 0.03:
                add_stereo(mix, idx, synth_car_metal(rng, pitch_scale=ps), x_w, gain=amp)
        else:
            amp = min(0.32, 0.36 * math.sqrt(imp))
            if amp > 0.025:
                add_stereo(mix, idx, synth_brick(rng, pitch_scale=ps), x_w, gain=amp)

    # 4. Relay clicks for windows and arc pops for neon signs
    for t_b, x_w, is_n in blackouts:
        idx = int(t_b * SR)
        add_stereo(mix, idx, synth_relay_snap(rng, is_neon=is_n), x_w, gain=0.28 if is_n else 0.13)

    # 5. A short stereo slapback
    wet = np.zeros_like(mix)
    for delay_ms, decay, cross in ((24, 0.22, False), (51, 0.15, True), (89, 0.09, False), (138, 0.05, True)):
        d = int(SR * delay_ms / 1000.0)
        if d < n_samples:
            if cross:
                wet[d:, 0] += mix[:-d, 1] * decay
                wet[d:, 1] += mix[:-d, 0] * decay
            else:
                wet[d:, 0] += mix[:-d, 0] * decay
                wet[d:, 1] += mix[:-d, 1] * decay
    mix = mix + wet

    # Fade in 0.12 s, fade out 0.45 s, soft-clip and normalise the peak to 0.84
    fi = int(0.12 * SR)
    fo = int(0.45 * SR)
    mix[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    mix[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    rms = float(np.sqrt(np.mean(mix ** 2)))
    if rms > 1e-6:
        mix = np.tanh(mix * (0.28 / max(rms, 0.08)))
    peak = float(np.max(np.abs(mix)))
    if peak > 1e-6:
        mix *= (0.84 / peak)

    out_wav = OUT / "mix.wav"
    pcm16 = np.clip(mix * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm16.tobytes())
    print(f"Wrote {out_wav} ({duration:.2f}s, 48kHz stereo, peak={float(np.max(np.abs(mix))):.3f}, rms={float(np.sqrt(np.mean(mix**2))):.4f})")


if __name__ == "__main__":
    main()
