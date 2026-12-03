"""Join the labelled frames and the sound into the film with FFmpeg.

  python scene/encode.py [FRAMES] [SOUND] [OUT]      (defaults: renders/film generated/film.wav renders/movement-no-1.mp4)

FRAMES holds the numbered PNGs of the 2D pass (000000.png ...). The labels are already in the frames; the encoder adds
only the film's fade in from black (0.4 s) and out to black (the last 1.1 s), and no grade.
"""
import os, subprocess, sys

FPS = 24


def main(frames='renders/film', sound='generated/film.wav', out='renders/movement-no-1.mp4'):
    n = len([f for f in os.listdir(frames) if f.endswith('.png') and f[:-4].isdigit()])
    end = n / FPS
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    subprocess.run([
        'ffmpeg', '-v', 'error', '-y', '-framerate', str(FPS), '-i', os.path.join(frames, '%06d.png'), '-i', sound,
        '-vf', 'fade=t=in:st=0:d=0.4,fade=t=out:st=%.3f:d=1.1' % (end - 1.1),
        '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k',
        '-shortest', '-movflags', '+faststart', out], check=True)
    print(out, '%d frames, %.2f s' % (n, end))


if __name__ == '__main__':
    main(*sys.argv[1:4])
