"""review.py FRAMES_DIR: per-frame metrics over the film's frames (story order): mean luma, frame-to-frame change,
isolated hot pixels (fireflies: a pixel far brighter than the median of its 3x3 neighbourhood), black frames.
Writes review.txt beside the frames and prints the outliers."""
import sys, glob, os
import numpy as np
from PIL import Image
root = sys.argv[1]; out = []
prev = None; k = 0
for s in ("s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9"):
    fs = sorted(glob.glob(f"{root}/{s}/*.png")); prev = None
    lum = []; jump = []; hot = []
    for f in fs:
        a = np.asarray(Image.open(f).convert("RGB"), np.float32); L = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        P = np.pad(L, 1, mode="edge")
        nb = np.stack([P[i:i + L.shape[0], j:j + L.shape[1]] for i in range(3) for j in range(3) if (i, j) != (1, 1)])
        h = int(((L - np.median(nb, axis=0)) > 90).sum())
        lum.append(L.mean()); hot.append(h); jump.append(0.0 if prev is None else float(np.abs(L - prev).mean())); prev = L
    lum = np.array(lum); jump = np.array(jump); hot = np.array(hot)
    line = (f"{s}: {len(fs)} frames, luma {lum.min():.1f}-{lum.max():.1f}, mean frame change {jump[1:].mean():.2f} (max {jump.max():.2f} at "
            f"{os.path.basename(fs[int(jump.argmax())])}), hot pixels max {hot.max()} (frames with >20: {(hot > 20).sum()}), black frames {(lum < 2).sum()}")
    print(line); out.append(line)
open(os.path.join(root, "review.txt"), "w").write("\n".join(out) + "\n")
