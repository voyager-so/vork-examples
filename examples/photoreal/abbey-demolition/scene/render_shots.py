"""Render the cut on Modal: each shot is a frame range of the playback scene under one locked camera.
Usage: python render_shots.py DIR TAKE shots.json [--gpu L4] [--chunk 24] [--parallel 8] [--only s2,s3] [--profile path_final.json]
Frames land in DIR/renders/<shot>/NNNNNN.png (frame number = sim frame at 24 fps)."""
import argparse, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument('dir'); ap.add_argument('take'); ap.add_argument('shots')
ap.add_argument('--gpu', default='L4'); ap.add_argument('--chunk', type=int, default=24); ap.add_argument('--parallel', type=int, default=8)
ap.add_argument('--only', default=''); ap.add_argument('--profile', default='path_final.json'); ap.add_argument('--scene', default='play.json')
ap.add_argument('--res', default=''); ap.add_argument('--exclude', action='append', default=[])
a = ap.parse_args()
shots = json.loads(Path(a.shots).read_text())['shots']
jobs = []
for s in shots:
    if a.only and s['name'] not in a.only.split(','): continue
    f0 = round(s['sim_start'] * 24); n = round(s['duration'] * 24)
    have = {int(p.stem) for p in Path(a.dir, 'renders', s['name']).glob('[0-9]*.png')}
    f = f0
    while f < f0 + n:
        e = min(f + a.chunk, f0 + n) - 1
        if not all(k in have for k in range(f, e + 1)): jobs.append((s['name'], s['cam'], f, e))
        f = e + 1
print(len(jobs), 'chunks to render', flush=True)
def run(job):
    name, cam, f, e = job
    res = f'--set resolution={a.res} ' if a.res else ''
    scene = a.scene if a.scene != 'play.json' else f'play_{cam}.json'
    cmd = (f"bash modal_frames.sh {a.dir} {a.take} {scene} x --profile ../{a.profile} {res}--set camera={cam} "
           f"--frame-start {f} --frame-end {e} --out renders/{name}")
    ex = []
    for x in a.exclude: ex += ['--exclude', x]
    t0 = time.time()
    r = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True)
    tail = [l for l in r.stdout.splitlines() if 'Rendered' in l or 'rror' in l or 'mvork: exit' in l]
    print(name, f, e, 'wall', round(time.time() - t0), '|', ' | '.join(t[:160] for t in tail[-3:]), flush=True)
    return r.returncode
with ThreadPoolExecutor(a.parallel) as ex_:
    rc = list(ex_.map(run, jobs))
print('done; failures', sum(1 for r in rc if r), flush=True)
