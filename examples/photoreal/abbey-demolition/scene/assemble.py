"""Concatenate the rendered shots in cut order and mux the soundtrack.
Usage: python assemble.py DIR shots.json sound.wav out.mp4"""
import json, subprocess, sys, shutil
from pathlib import Path
d, shots, wav, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())['shots'], sys.argv[3], sys.argv[4]
seq = d / 'renders' / '_cut'; shutil.rmtree(seq, ignore_errors=True); seq.mkdir(parents=True)
k = 0; grades = []
for s in shots:
    if s.get('gamma'): grades.append(f"eq=gamma={s['gamma']}:enable='between(n,{k},{k + round(s['duration'] * 24) - 1})'")
    f0 = round(s['sim_start'] * 24)
    for i in range(round(s['duration'] * 24)):
        src = d / 'renders' / s['name'] / f'{f0 + i:06d}.png'
        if not src.exists(): raise SystemExit(f'missing {src}')
        (seq / f'{k:06d}.png').symlink_to(src.resolve()); k += 1
cmd = ['nice', '-n', '19', 'ffmpeg', '-v', 'error', '-y', '-threads', '8', '-framerate', '24', '-i', str(seq / '%06d.png'), '-i', wav,
       *(['-vf', ','.join(grades)] if grades else []), '-c:v', 'libx264', '-preset', 'slow', '-crf', '15', '-pix_fmt', 'yuv420p', '-color_primaries', 'bt709', '-color_trc', 'bt709',
       '-colorspace', 'bt709', '-c:a', 'aac', '-b:a', '256k', '-shortest', '-movflags', '+faststart', out]
subprocess.run(cmd, check=True)
print('wrote', out, 'frames', k, 'seconds', k / 24)
