import json, math, sys
import numpy as np
sc = json.load(open(sys.argv[1]))
tr = {tuple(t["path"]): t["keys"] for t in sc["animation"][0]["tracks"]}
P = tr[("nodes","cam","translation")]; T = tr[("nodes","cam","target")]
ts = np.array([k[0] for k in P]); p = np.array([k[1] for k in P]); g = np.array([k[1] for k in T])
d = g - p; d /= np.linalg.norm(d, axis=1, keepdims=True)
yaw = np.unwrap(np.arctan2(d[:,2], d[:,0])); pitch = np.arcsin(d[:,1])
dt = np.gradient(ts)
def rate(x): return np.gradient(x, ts)
wy = np.degrees(rate(yaw)); wp = np.degrees(rate(pitch))
ang = np.degrees(np.arccos(np.clip(np.sum(d[1:]*d[:-1],1),-1,1)))/np.diff(ts)
ay = rate(wy); ap = rate(wp)
v = np.linalg.norm(np.gradient(p, ts, axis=0), axis=1)
vh = np.linalg.norm(np.gradient(p[:,[0,2]], ts, axis=0), axis=1)
vv = np.abs(rate(p[:,1]))
acc = np.linalg.norm(np.gradient(np.gradient(p, ts, axis=0), ts, axis=0), axis=1)
print("pan max %.2f deg/s  tilt max %.2f deg/s  total angular max %.2f deg/s" % (abs(wy).max(), abs(wp).max(), ang.max()))
print("pan acc max %.1f deg/s2  tilt acc max %.1f deg/s2" % (abs(ay).max(), abs(ap).max()))
print("speed max %.2f m/s (horiz %.2f, vert %.2f)  accel max %.2f m/s2" % (v.max(), vh.max(), vv.max(), acc.max()))
print("height range %.2f .. %.2f" % (p[:,1].min(), p[:,1].max()))
print("yaw total %.1f deg, pitch range %.1f..%.1f" % (np.degrees(yaw.max()-yaw.min()), np.degrees(pitch.min()), np.degrees(pitch.max())))
for t0 in range(0,17,2):
    i = np.argmin(abs(ts-t0)); print(" t=%2d pan %.2f tilt %.2f v %.2f vz %.2f" % (t0, wy[i], wp[i], v[i], rate(p[:,1])[i]))
