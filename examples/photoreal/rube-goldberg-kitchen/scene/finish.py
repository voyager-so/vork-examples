"""Assemble delivery: join the chunk masters, add lens vignette and fine grain, lay the Foley, verify, contact-sheet."""
import json, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw

R = Path('renders/final2')
FRAMES = 393
LENS = "vignette=PI/16,noise=alls=4:allf=t+u"

def ff(*a):
    subprocess.run(['nice', '-n', '19', 'ffmpeg', '-y', '-v', 'error', '-threads', '4', *a], check=True)

chunks = sorted(R.glob('chunk_*.mkv'))
print('chunks', [c.name for c in chunks])
for m in R.glob('*.meta.json'):
    meta = json.loads(m.read_text())
    ad = json.dumps(meta).lower()
    assert '"adaptive": {"enabled": false' in ad.replace('\n', '') or '"enabled": false' in ad, m
(R / 'join.txt').write_text(''.join(f"file '{c.name}'\n" for c in chunks))
ff('-f', 'concat', '-safe', '0', '-i', str(R / 'join.txt'), '-i', 'audio/kitchen.wav',
   '-vf', LENS + ',scale=out_color_matrix=bt709:out_range=tv,format=yuv420p', '-r', '24',
   '-c:v', 'libx264', '-preset', 'slow', '-crf', '15', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
   '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', 'motion.mp4')
probe = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-show_streams', '-of', 'json', 'motion.mp4'],
                                  capture_output=True, text=True).stdout)
v = next(s for s in probe['streams'] if s['codec_type'] == 'video')
a = next(s for s in probe['streams'] if s['codec_type'] == 'audio')
print('video', v['width'], v['height'], v['r_frame_rate'], 'frames', v['nb_read_frames'], 'dur', v['duration'], '| audio', a['codec_name'], a['duration'])
assert (v['width'], v['height'], v['r_frame_rate']) == (1920, 1080, '24/1') and int(v['nb_read_frames']) == FRAMES
# contact sheet, 4 fps
tmp = Path('renders/review'); tmp.mkdir(exist_ok=True)
for f in tmp.glob('*.jpg'):
    f.unlink()
ff('-i', 'motion.mp4', '-vf', "select='not(mod(n,6))',scale=320:180", '-fps_mode', 'vfr', '-q:v', '3', str(tmp / '%03d.jpg'))
pics = sorted(tmp.glob('*.jpg'))
cols = 8; rows = (len(pics) + cols - 1) // cols
sheet = Image.new('RGB', (cols * 320, rows * 198), (24, 24, 24)); d = ImageDraw.Draw(sheet)
for i, p in enumerate(pics):
    x, y = i % cols * 320, i // cols * 198
    sheet.paste(Image.open(p), (x, y)); d.text((x + 6, y + 182), f'{i / 4:05.2f} s', fill=(240, 236, 220))
sheet.save('contact-sheet.jpg', quality=90)
print('contact sheet', sheet.size, len(pics), 'frames')
# stills
names = {46: '01-books-mid-wave', 110: '02-oranges-round-the-corner', 181: '03-melon-off-the-crock', 247: '04-boards-climb-the-steps',
         296: '05-cereal-into-the-bowl', 378: '06-breakfast-is-served'}
Path('stills').mkdir(exist_ok=True)
for f, n in names.items():
    src = Path(f'renders/stills2/still_{f:04d}.png')
    if src.exists():
        ff('-i', str(src), '-vf', 'vignette=PI/16,noise=alls=3:allf=u', f'stills/{n}.png')
        assert Image.open(f'stills/{n}.png').size == (1920, 1080)
print('stills', sorted(p.name for p in Path('stills').glob('*.png')))
