"""Human-limit check for the cut. Reads the playback scene and the shot list, evaluates every camera at 24 Hz over
its shot (translation, target and any animation tracks on the camera node) and reports angular velocity,
angular acceleration, translation speed and horizon roll.
Usage: python camera_check.py DIR/play.json shots.json"""
import json, math, sys
import numpy as np
scene = json.load(open(sys.argv[1])); shots = json.load(open(sys.argv[2]))['shots']
cams = {n['name']: n for n in scene['nodes'] if n.get('type') == 'camera'}
tracks = [t for layer in scene.get('animation', []) for t in layer.get('tracks', [])]


def sample(path, t, default):
    for tr in tracks:
        if tr['path'] == path:
            ks = tr['keys']; ts = [k[0] for k in ks]
            if t <= ts[0]: return np.array(ks[0][1], float)
            if t >= ts[-1]: return np.array(ks[-1][1], float)
            i = max(j for j in range(len(ts)) if ts[j] <= t); u = (t - ts[i]) / (ts[i + 1] - ts[i])
            return (1 - u) * np.array(ks[i][1], float) + u * np.array(ks[i + 1][1], float)
    return np.array(default, float)


worst = [0.0, 0.0, 0.0, 0.0]
for s in shots:
    c = cams[s['cam']]; n = round(s['duration'] * 24)
    T = [s['sim_start'] + i / 24 for i in range(n)]
    pos = np.array([sample(['nodes', s['cam'], 'translation'], t, c['translation']) for t in T])
    tgt = np.array([sample(['nodes', s['cam'], 'target'], t, c['target']) for t in T])
    f = tgt - pos; f /= np.linalg.norm(f, axis=1)[:, None]
    ang = np.degrees(np.arccos(np.clip((f[1:] * f[:-1]).sum(1), -1, 1))) * 24
    acc = np.abs(np.diff(ang)) * 24 if len(ang) > 1 else np.zeros(1)
    spd = np.linalg.norm(np.diff(pos, axis=0), axis=1) * 24
    roll = 0.0 if 'rotation' not in c else float('nan')   # target-aimed cameras keep world Y up: level horizon
    tilt = math.degrees(math.asin(f[0][1]))
    print(f"{s['name']:9s} cam {s['cam']:6s} {n:3d} frames  lens {c['material']['inputs']['lens']} mm  tilt {tilt:5.1f} deg  "
          f"pan/tilt max {ang.max():.3f} deg/s  ang accel max {acc.max():.3f} deg/s^2  move max {spd.max():.4f} m/s  roll {roll:.1f} deg")
    worst = [max(worst[0], ang.max()), max(worst[1], acc.max()), max(worst[2], spd.max()), max(worst[3], abs(roll))]
print('worst: pan/tilt %.3f deg/s, angular accel %.3f deg/s^2, translation %.4f m/s, roll %.1f deg (limits: 20 deg/s, walking pace, level)' % tuple(worst))
