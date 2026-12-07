python3 - << 'EOF'
import pathlib, os, shutil

all_dir = pathlib.Path("work/all_frames_v2")
if all_dir.exists():
    shutil.rmtree(all_dir)
all_dir.mkdir(parents=True)

found = {}
for c in range(8):
    cdir = pathlib.Path(f"render_stage/renders/v2_c{c}")
    for p in sorted(cdir.glob("*.png")):
        digits = "".join(ch for ch in p.stem if ch.isdigit())
        found[int(digits)] = p.resolve()

print(f"Found {len(found)} v2 PNG frames (min={min(found)}, max={max(found)})")
missing = [i for i in range(444) if i not in found]
if missing:
    print("MISSING FRAMES:", missing)
    raise SystemExit(1)

for i in range(444):
    os.symlink(found[i], all_dir / f"{i:06d}.png")
print("All 444 v2 frames verified and linked cleanly!")
EOF

# Encode v2 1920x1080 24fps H.264 + 18.5s collision-timed stereo AAC under nice -n 19
nice -n 19 ffmpeg -y -threads 8 \
  -framerate 24 -i work/all_frames_v2/%06d.png \
  -i work/motion_audio_v2.wav \
  -c:v libx264 -profile:v high -level 4.1 -crf 17 -preset slow -pix_fmt yuv420p \
  -c:a aac -b:a 256k -ar 48000 -ac 2 \
  -shortest -movflags +faststart \
  motion.mp4 2>&1 | tail -n 18

ffprobe -v error -show_entries format=duration,size:stream=codec_name,width,height,r_frame_rate,nb_frames,sample_rate,channels -of default=noprint_wrappers=1 motion.mp4

# Verify clean shutter-aligned camera cuts at frames 72, 108, 162, 348 + build 4 fps contact sheets
nice -n 19 python3 - << 'EOF'
import numpy as np
from PIL import Image, ImageDraw

for f_pre, f_post in [(71, 72), (107, 108), (161, 162), (347, 348)]:
    im_a = np.asarray(Image.open(f"work/all_frames_v2/{f_pre:06d}.png"), dtype=np.float32)
    im_b = np.asarray(Image.open(f"work/all_frames_v2/{f_post:06d}.png"), dtype=np.float32)
    im_c = np.asarray(Image.open(f"work/all_frames_v2/{f_post+1:06d}.png"), dtype=np.float32)
    diff_cut = float(np.mean(np.abs(im_b - im_a)))
    diff_next = float(np.mean(np.abs(im_c - im_b)))
    print(f"Cut {f_pre:03d}->{f_post:03d}: MAD across cut = {diff_cut:.2f}, MAD next frame = {diff_next:.2f} (clean={diff_cut > 15 and diff_next < 12})")

frames = [i for i in range(0, 444, 6)]  # 24fps / 6 = 4 fps -> 74 frames!
tw, th = 320, 180
cols, rows = 6, 7  # 42 frames per sheet

for s_idx, chunk in enumerate([frames[:42], frames[42:]]):
    sheet = Image.new("RGB", (cols * tw, rows * th), (14, 14, 16))
    draw = ImageDraw.Draw(sheet)
    for k, fi in enumerate(chunk):
        r, c = divmod(k, cols)
        im = Image.open(f"work/all_frames_v2/{fi:06d}.png").resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(im, (c * tw, r * th))
        label = f"f{fi:03d} ({fi/24.0:4.2f}s)"
        draw.rectangle([c*tw + 4, r*th + 4, c*tw + 112, r*th + 20], fill=(0, 0, 0))
        draw.text((c*tw + 8, r*th + 6), label, fill=(255, 240, 180))
    out_p = f"work/contact_sheet_v2_{s_idx+1}.jpg"
    sheet.save(out_p, quality=90)
    print(f"Saved {out_p} ({len(chunk)} frames at 4 fps)")
EOF
