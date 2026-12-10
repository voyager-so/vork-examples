"""Compare the simulated tick with a recording of a real 28,800 vph watch.

A lever escapement's tick is three sounds: the impulse pin meeting the fork (unlocking),
the escape tooth catching the pallet's impulse face, and the tooth dropping onto the
other pallet as the fork reaches its banking. This script measures the spacing of those
three pulses in assets/audio/watch-ticking-contact-mic.mp3 (CC0, Astounded) and prints it
beside the spacing of the corresponding events in generated/sim/events.json.
"""
import json
import pathlib
import subprocess

import numpy as np
import scipy.signal as sg

ROOT = pathlib.Path(__file__).resolve().parent.parent
SR = 48000


def recording_pulses():
    src = ROOT / 'assets' / 'audio' / 'watch-ticking-contact-mic.mp3'
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', str(src), '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype='<f4').astype(np.float64)
    env = np.sqrt(sg.convolve(x * x, np.ones(24) / 24, mode='same'))
    smooth = sg.convolve(env, np.ones(480) / 480, mode='same')
    ticks, _ = sg.find_peaks(smooth, distance=int(0.1 * SR), height=np.percentile(env, 95) * 0.3)
    rate = 1 / np.median(np.diff(ticks) / SR)
    segs = []
    for p in ticks[5:300]:
        a = p - int(0.02 * SR)
        seg = env[a:a + int(0.04 * SR)]
        if len(seg) < int(0.04 * SR):
            continue
        onset = a + int(np.argmax(seg > 0.2 * seg.max()))
        segs.append(env[onset - 144:onset - 144 + int(0.022 * SR)])
    avg = np.mean(segs, axis=0)
    avg /= avg.max()
    t = np.arange(len(avg)) / SR * 1e3 - 3.0
    peaks, _ = sg.find_peaks(avg, height=0.45, distance=60)
    return rate, t[peaks], avg[peaks]


def simulated_pulses():
    ev = json.load(open(ROOT / 'generated' / 'sim' / 'events.json'))
    first = [e for e in ev['events'] if e['t'] < ev['period'] / 2]
    unlock = min(e['t'] for e in first if e['kind'] == 0)
    catch = max((e for e in first if e['kind'] == 1 and e['t'] > unlock + 0.0005), key=lambda e: e['speed'])
    drop = max((e for e in first if e['kind'] == 2), key=lambda e: e['speed'])
    bank = min(e['t'] for e in first if e['kind'] in (3, 4))
    return 2 / ev['period'], np.array([0.0, catch['t'] - unlock, drop['t'] - unlock]) * 1e3, (bank - unlock) * 1e3


def main():
    rate, times, levels = recording_pulses()
    srate, stimes, bank = simulated_pulses()
    print(f'recording:  {rate:.2f} ticks/s, pulses at {np.round(times - times[0], 2)} ms (levels {np.round(levels, 2)})')
    print(f'simulation: {srate:.2f} ticks/s, unlock 0, tooth on impulse face {stimes[1]:.2f}, drop onto the other pallet {stimes[2]:.2f} ms'
          f' (fork on banking {bank:.2f} ms)')
    json.dump(dict(recording=dict(ticks_per_second=rate, pulses_ms=(times - times[0]).tolist(), levels=levels.tolist()),
                   simulation=dict(ticks_per_second=srate, pulses_ms=stimes.tolist(), banking_ms=bank)),
              open(ROOT / 'generated' / 'sim' / 'tick_check.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
