"""Audit Clank's waddle in s01 and s10: how far a planted sole slides per frame, and sole height (penetration)."""
import math, numpy as np
import shots as SH
import rig as RG
from mesh import T, Rz, Rx
from common import align_y

def audit(name, t, rate, amp, R0=np.eye(4), start=(0, 0, 0), yaw=0.0):
    root, roll, fdz, p = SH.walk(t, rate, amp, start=start, yaw=yaw)
    worst_slide = 0; worst_pen = 0
    pts = {}
    for sx in (-1, 1):
        P = []
        for i in range(len(t)):
            pv = -RG.C_PIVX if roll[i] >= 0 else RG.C_PIVX
            R = T(pv, 0, 0.006) @ Rz(roll[i]) @ T(-pv, 0, -0.006)
            rk = R0 @ root[i] @ R
            Fm = rk @ T(0, 0, fdz[sx][i]) @ T(*RG.C_FOOT[sx])
            # the sole's four bottom corners (foot box 36 x 54 mm, bottom at y=0 in the foot frame)
            c = [Fm @ np.array([x, 0.0, z, 1.0]) for x in (-0.018, 0.018) for z in (-0.027, 0.027)]
            P.append(np.array(c)[:, :3])
        P = np.array(P)
        pts[sx] = P
        lowest = P[:, :, 1].min(1)
        worst_pen = min(worst_pen, lowest.min())
        planted = lowest < 0.0005
        d = np.linalg.norm(np.diff(P[:, :, [0, 2]].mean(1), axis=0), axis=1)
        st = planted[1:] & planted[:-1]
        if st.any():
            worst_slide = max(worst_slide, d[st].max() * 4)          # per 24 fps frame (4 samples)
    print(f"{name}: worst planted-sole slide {worst_slide * 1000:.2f} mm/frame, lowest sole corner {worst_pen * 1000:.3f} mm")

t = np.arange(int(SH.dur("s01") * 96) + 1) / 96
rate, amp = SH.s01_motion(t)
audit("s01", t, rate, amp, start=SH.S01_START, yaw=SH.S01_YAW)
t = np.arange(int(SH.dur("s10") * 96) + 1) / 96
rate = SH.kv(t, [(0, 0.0), (6.7, 0.0), (7.3, 2.0), (10.75, 2.0)]); amp = SH.kv(t, [(0, 0.0), (6.7, 0.0), (7.2, 0.07), (10.75, 0.07)])
R0, _ = SH.end_root_s01()
audit("s10", t, rate, amp, R0=R0)
