"""Write one vork scene per shot and format into generated/film/.

usage: 04_shots.py [shot-name ...]      (no names: all shots)
Each shot gives <shot>_h.json (1920x1080) and <shot>_v.json (1080x1920), plus <shot>_<fmt>.npz
with the camera and the tracked points at every frame, which the edit uses for its labels.
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scene'))
from watch.design import AUTO
from watch.film import Film, FPS, FORMATS
from watch.scenegen import write_json
import shots as shot_table


def main():
    film = Film(ROOT)
    names = sys.argv[1:] or [s['name'] for s in shot_table.SHOTS]
    index_path = film.dir / 'shots.json'
    index = json.load(open(index_path)) if index_path.exists() else {}
    for shot in shot_table.SHOTS:
        if shot['name'] not in names:
            continue
        formats = [f for f in FORMATS if f in shot.get('cameras', {'h': 1})]
        index[shot['name']] = dict(frames=shot['frames'], samples=shot.get('samples', shot_table.DEFAULT_SAMPLES), formats=formats,
                                   pre=shot.get('pre', 0.0), nominal=shot.get('nominal', shot['frames'] / FPS), anchor=shot.get('anchor'),
                                   labels=shot.get('labels', []), caption=shot.get('caption', {}))
        for fmt in formats:
            scene, ch, t, side = film.scene(shot, fmt)
            path = film.dir / f"{shot['name']}_{fmt}.json"
            write_json(path, scene)
            np.savez_compressed(film.dir / f"{shot['name']}_{fmt}.npz", **side)
            ntracks = len(scene['animation'][0]['tracks'])
            nkeys = sum(len(tr['keys']) for tr in scene['animation'][0]['tracks'])
            print(f"{shot['name']}_{fmt}: {shot['frames']} frames, {ntracks} tracks, {nkeys} keys, {path.stat().st_size / 1e6:.2f} MB, "
                  f"tau {ch['tau'][0]:.4f}..{ch['tau'][-1]:.4f} s, rotor {np.degrees(ch['rotor'][0]):.0f}..{np.degrees(ch['rotor'][-1]):.0f} deg, "
                  f"pawl teeth {ch['advance'][-1] / (2 * np.pi / AUTO['pawl_teeth']):.1f}")
    json.dump(index, open(index_path, 'w'), indent=1)
    profile = {'version': 1, 'base': 'std/path', 'sampling': {'samples': shot_table.DEFAULT_SAMPLES, 'noise_target': None}}
    json.dump(profile, open(film.dir / 'profile.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
