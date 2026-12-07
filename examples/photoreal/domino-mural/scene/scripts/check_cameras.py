"""Verify human camera motion limits (angular vel/acc, linear speed, roll) across all shots."""
import math
import numpy as np

def normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array([0.0, 0.0, -1.0])

def look_at_R(eye, target, up_hint=np.array([0.0, 1.0, 0.0])):
    fwd = normalize(target - eye)
    right = normalize(np.cross(fwd, up_hint))
    up = np.cross(right, fwd)
    # Camera columns: +X=right, +Y=up, +Z=-fwd
    return np.column_stack([right, up, -fwd])

def quat_to_R(q):
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])

def eval_hermite(keys, t):
    """Evaluate CUBICSPLINE with zero tangents (smooth ease-in/out)."""
    if t <= keys[0][0]:
        return np.array(keys[0][1], dtype=np.float64)
    if t >= keys[-1][0]:
        return np.array(keys[-1][1], dtype=np.float64)
    for i in range(len(keys) - 1):
        t0, v0 = keys[i][0], np.array(keys[i][1], dtype=np.float64)
        t1, v1 = keys[i+1][0], np.array(keys[i+1][1], dtype=np.float64)
        if t0 <= t <= t1:
            u = (t - t0) / max(1e-9, t1 - t0)
            s = u * u * (3.0 - 2.0 * u)  # zero-tangent cubic Hermite
            return v0 * (1.0 - s) + v1 * s
    return np.array(keys[-1][1], dtype=np.float64)

def analyze_shot(name, t_start, t_end, pos_keys, tgt_keys=None, fixed_q=None, dt=1.0/24.0):
    ts = np.arange(t_start, t_end + 1e-6, dt)
    positions = [eval_hermite(pos_keys, t) for t in ts]
    Rs = []
    rolls_deg = []
    for i, t in enumerate(ts):
        if fixed_q is not None:
            R = quat_to_R(fixed_q)
            rolls_deg.append(0.0)
        else:
            tgt = eval_hermite(tgt_keys, t)
            R = look_at_R(positions[i], tgt)
            # Horizon roll: angle between camera right axis and horizontal plane
            rolls_deg.append(abs(math.degrees(math.asin(max(-1.0, min(1.0, R[1, 0]))))))
        Rs.append(R)

    lin_speeds = [np.linalg.norm(positions[i+1] - positions[i]) / dt for i in range(len(ts)-1)]
    ang_vels = []
    for i in range(len(ts)-1):
        R_rel = Rs[i].T @ Rs[i+1]
        tr = max(-1.0, min(3.0, float(np.trace(R_rel))))
        ang = math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5)))
        ang_vels.append(math.degrees(ang) / dt)
    ang_accs = [abs(ang_vels[i+1] - ang_vels[i]) / dt for i in range(len(ang_vels)-1)] if len(ang_vels) > 1 else [0.0]

    res = {
        "shot": name,
        "span_s": [round(t_start, 3), round(t_end, 3)],
        "max_linear_m_s": round(max(lin_speeds) if lin_speeds else 0.0, 3),
        "max_ang_vel_deg_s": round(max(ang_vels) if ang_vels else 0.0, 2),
        "max_ang_acc_deg_s2": round(max(ang_accs) if ang_accs else 0.0, 2),
        "max_roll_deg": round(max(rolls_deg), 3),
    }
    return res

if __name__ == "__main__":
    print("check_cameras module ready")
