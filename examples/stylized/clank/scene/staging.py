"""Staging shared by the three performances: where Clank and Peep stand, the winding grip, and a fresh scene.

Stage frame (room.py): Clank stands near the origin on the drawing, facing the camera and turned a little to his
left; Peep stands by his right hand, close enough that Clank can bow and turn the key on Peep's back from above.
Peep is placed by code from Clank's winding pose, so the claw really sits on the key.
"""
import math
import numpy as np
from mesh import T, S, Rx, Ry, Rz
from common import Scene, keyed
import clank as CL
import peep as PP
import room as RM
import rig as RG
from rig import Clank, Peep, L1, L2, C_GRIP, C_SHOULDER

G = RM.PAPER_Y
CLANK_AT = (0.05, 0.0)
CLANK_YAW = 0.42
ROOT_C = T(CLANK_AT[0], G, CLANK_AT[1]) @ Ry(CLANK_YAW)
BOW = 0.30                   # hip pitch while winding
LEGUP = 0.004                # legs telescope up in the bow so the waist clears the feet
GRIP_R = 0.0046              # where on the key's wing the claw bites, from the shaft
PEEP_YAW = 0.9
KEY_TOP = PP.KEY_BASE[1] + PP.KEY_LOBE_Y + PP.KEY_LOBE_H


def clank_torso(root, y, tp):
    return root @ T(0, y, 0) @ T(0, 0.036, 0) @ Rx(tp) @ T(0, -0.036, 0)


def shoulder(root, y, tp, sx=-1):
    return (clank_torso(root, y, tp) @ np.r_[C_SHOULDER[sx], 1.0])[:3]


SLEEP = dict(y=-0.0012, pitch=0.14)      # Peep run down: sagged on its springs, tipped forward


def peep_body(root, y, pitch):
    hipc = np.array([0.0, PP.HIP[1][1], PP.HIP[1][2]])
    return root @ T(0, y, 0) @ T(*hipc) @ Rx(pitch) @ T(*(-hipc))


def place_peep():
    """Peep's root so that the top of its key (in its run-down pose) is where Clank's right claw comes down."""
    S0 = shoulder(ROOT_C, LEGUP, BOW)
    Rp = Ry(PEEP_YAW)
    B = peep_body(Rp, **SLEEP)
    K0 = B @ T(*PP.KEY_BASE)
    top = (K0 @ np.array([0, PP.KEY_LOBE_Y + PP.KEY_LOBE_H * 0.92 + 0.001, 0, 1.0]))[:3]      # key top, root at the origin
    E = top + (L2 + C_GRIP) * K0[:3, 1]
    D = math.sqrt(max(L1 ** 2 - (G + E[1] - S0[1]) ** 2, 1e-6))
    fwd = ROOT_C[:3, 2]; right = -ROOT_C[:3, 0]
    d = math.cos(0.75) * fwd + math.sin(0.75) * right          # out to his front right
    at = S0 + D * d                                            # where the elbow should be, in plan
    return T(at[0] - E[0], G, at[2] - E[2]) @ Rp


ROOT_P = place_peep()


def grip_point(peep_body_m, phi):
    """World point where the claw ring centres on the key's wing, the wing's normal and the key's axis."""
    Km = peep_body_m @ T(*PP.KEY_BASE) @ Ry(phi)
    C = (Km @ np.array([GRIP_R, PP.KEY_LOBE_Y + PP.KEY_LOBE_H * 0.92 + 0.0022, 0, 1.0]))[:3]
    return C, Km[:3, 2], Km[:3, 1]


def solve_bow(root, y, C, up, tp0=BOW):
    """Hip pitch that puts the shoulder exactly one upper-arm length from the elbow above the grip point."""
    E = C + (L2 + C_GRIP) * up
    lo, hi = 0.08, 0.5
    f = lambda tp: np.linalg.norm(E - shoulder(root, y, tp)) - L1
    if f(lo) * f(hi) > 0:
        return lo if abs(f(lo)) < abs(f(hi)) else hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def new_scene(name, dur, res=(1920, 1080), blur=True, **lk):
    sc = Scene(name)
    sc.render.update(resolution=list(res), duration=dur, fps=24)
    if blur:
        sc.render["motion_blur"] = {"shutter": 0.5}
    CL.materials(sc)
    sc.mats.pop("eyeprint", None); sc.imgs.pop("eye", None)
    RM.desk(sc); RM.wall_with_window(sc); RM.props(sc); RM.room_shell(sc); RM.dressing(sc)
    RM.lights(sc, **lk)
    return sc, Clank(sc), Peep(sc)


def K(t, keys):
    return np.array([keyed(x, keys) for x in t])


def hang_arm(torso, sx, a=0.05, f=0.02, e=0.18):
    return Clank.arm_fk(torso, sx, a, f, e)


def look_at_local(M, p):
    """Yaw and pitch (nod-down positive) that point +Z of frame M at world point p."""
    q = np.linalg.inv(M) @ np.r_[p, 1.0]
    return math.atan2(q[0], q[2]), -math.atan2(q[1], math.hypot(q[0], q[2]))
