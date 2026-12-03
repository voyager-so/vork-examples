"""Join the rendered frames and the sound into the film with FFmpeg.

  python scene/encode.py [FRAMES] [SOUND] [OUT]      (defaults: renders/frames renders/sound.wav renders/evening-in-the-valley.mp4)

FRAMES holds the numbered PNGs from `vork render` (000000.png ...). The sound fades in and out by itself; the encoder
adds no picture fade and no grade.
"""
import os, subprocess, sys

FPS = 24


def main(frames='renders/frames', sound='renders/sound.wav', out='renders/evening-in-the-valley.mp4'):
    n = len([f for f in os.listdir(frames) if f.endswith('.png') and f[:-4].isdigit()])
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    subprocess.run([
        'ffmpeg', '-v', 'error', '-y', '-framerate', str(FPS), '-i', os.path.join(frames, '%06d.png'), '-i', sound,
        '-c:v', 'libx264', '-preset', 'slow', '-crf', '14', '-pix_fmt', 'yuv420p',
        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
        '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', out], check=True)
    print(out, '%d frames, %.2f s' % (n, n / FPS))


if __name__ == '__main__':
    main(*sys.argv[1:4])
