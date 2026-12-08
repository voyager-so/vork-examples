"""digest.py STEM OUT: a small fingerprint of a take (positions of every body at a few ticks)."""
import sys, json, hashlib
import numpy as np
from read_take import read_take
d, _ = read_take(sys.argv[1])
out = {}
for n in sorted(d):
    p = d[n]['pos']
    idx = [0, len(p) // 4, len(p) // 2, 3 * len(p) // 4, len(p) - 1]
    out[n] = [hashlib.sha1(p[i].tobytes()).hexdigest()[:12] for i in idx]
whole = hashlib.sha1(b''.join(d[n]['pos'].tobytes() for n in sorted(d))).hexdigest()
json.dump(dict(whole=whole, bodies=out), open(sys.argv[2], 'w'))
print('digest', whole)
