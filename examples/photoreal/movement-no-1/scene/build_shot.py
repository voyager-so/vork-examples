"""Build the film's 3D scene: python scene/build_shot.py [NAME] [--res WxH] [--cam CAMSPEC] [--still T]
  -> generated/NAME.json + NAME.bin + NAME.events.json (the pluck times the sound uses). NAME defaults to film."""
import os, sys, math, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import movement as mv
import animate as an
from scene import SceneWriter, room, MM, quat_x, quat_mul
import camera as camspec

ap = argparse.ArgumentParser()
ap.add_argument('name', nargs='?', default='film'); ap.add_argument('--res', default='1920x1080'); ap.add_argument('--cam', default='shot')
ap.add_argument('--blur', type=float, default=0.5); ap.add_argument('--still', type=float, default=None)
ap.add_argument('--room', type=float, default=1.0); ap.add_argument('--studio', type=float, default=0.0)
a = ap.parse_args()

parts, G = mv.build()
pins = an.pin_angles()
mv.add_pins(parts, pins)
sw = SceneWriter(a.name)
sw.part_nodes(parts, {('cylinder', 'brass'): 'brass_cyl'})
names = list(parts.keys())
dt = 1.0 / (an.FPS * 4)
times = np.round(np.arange(0, an.DURATION + 1e-9, dt), 6)
if a.still is not None:
    times = np.array([a.still])
rot_parts = ['cylinder', 'barrel', 'intermediate', 'fly']
offs = [an.offsets(t, names) for t in times]
angs = [an.train_angles(t, G) for t in times]
for n in names:
    piv = parts[n].pivot
    keys = [[float(t), [float(v) for v in (piv + o[n]) * MM]] for t, o in zip(times, offs)]
    # drop runs of identical keys (keep ends)
    keep = [k for i, k in enumerate(keys) if i == 0 or i == len(keys) - 1 or k[1] != keys[i - 1][1] or k[1] != keys[i + 1][1]]
    sw.track(n, 'translation', keep)
    if n in rot_parts:
        sw.track(n, 'rotation', [[float(t), quat_x(g[n])] for t, g in zip(times, angs)])
# teeth: lifted by pins, ringing after release, damped short of the next pin (animate.teeth_track)
an.set_gears(G)
if a.still is None:
    tt, tang, events = an.teeth_track(pins)
else:
    tt, tang, events = np.array([a.still]), an.teeth_angles_at(a.still, pins)[None, :], []
for i in range(mv.N_TEETH):
    keys = [[float(t), quat_x(float(v))] for t, v in zip(tt, tang[:, i])]
    keep = [k for idx, k in enumerate(keys) if idx == 0 or idx == len(keys) - 1 or k[1] != keys[idx - 1][1] or k[1] != keys[idx + 1][1]]
    sw.track('tooth%02d' % i, 'rotation', keep)
cam_nodes_tracks = camspec.camera(a.cam, times)
ap2 = dict(room_level=a.room, studio_level=a.studio)
if a.still is not None and a.cam == 'shot':
    ap2['room_level'], ap2['studio_level'] = an.light_levels(a.still)
nodes = room(sw, cam_nodes_tracks['pos0'], cam_nodes_tracks['tgt0'], lens=cam_nodes_tracks['lens'],
             fstop=cam_nodes_tracks['fstop'], focus=cam_nodes_tracks.get('focus'), **ap2)
for path, keys in cam_nodes_tracks['tracks']:
    sw.tracks.append({"path": path, "interpolation": "LINEAR", "keys": keys})
import scene as scn
if a.still is None:
    lt = np.round(np.arange(0, an.DURATION + 1e-9, 1.0 / 12), 6)
    lv = [an.light_levels(float(t)) for t in lt]
    for nm, full in scn.ROOM_LIGHTS.items():
        sw.tracks.append({"path": ["nodes", nm, "energy"], "keys": [[float(t), full * r + (0.002 if nm == 'env' else 0)] for t, (r, s_) in zip(lt, lv)]})
    for nm, full in scn.STUDIO_LIGHTS.items():
        sp_ = 0.25 if nm in ('rim_l', 'rim_r') else 0.0
        sw.tracks.append({"path": ["nodes", nm, "energy"], "keys": [[float(t), full * max(s_, sp_ * r)] for t, (r, s_) in zip(lt, lv)]})
w, h = [int(v) for v in a.res.split('x')]
render = {"resolution": [w, h], "fps": an.FPS, "camera": "cam", "duration": an.DURATION,
          "aovs": [{"name": "fullbudget", "type": "value"}]}
if a.blur > 0:
    render["motion_blur"] = {"shutter": a.blur}
p = sw.write(render, nodes)
json.dump({"events": events, "pins": [(k, tau, psi) for k, tau, psi in pins]}, open(os.path.join(scn.BUILD, '%s.events.json' % a.name), 'w'))
print(p, len(events), 'plucks')
