#!/usr/bin/env python3
"""Build the 3D and readout scenes for each shot in film.json from saved physics poses."""

import argparse
import json
import subprocess
import sys

import numpy as np

from paths import ASSETS, GENERATED, HERE

FLOOR = 0.30
AFTER_HIT = 0.45
GOING_DOWN = 0.80
BEFORE_RELEASE = 0.10


def touchdowns(time, height):
    """A foot touches down below 4.5 cm after rising above 8 cm."""
    contacts = []
    raised = False
    for t, h in zip(time, height):
        if h > 0.08:
            raised = True
        elif raised and h < 0.045:
            contacts.append(float(t))
            raised = False
    return contacts


def cut(rollout, start, length, fps):
    time = rollout["time"]
    names = rollout["bodies"].tolist()
    height = rollout["xpos"][:, :, 2]
    first_contact = height[:, [names.index(n) for n in ("torso", "head", "pelvis")]].min(1)
    hits = np.flatnonzero((first_contact < FLOOR) & (time > start))
    if len(hits) and time[hits[0]] + AFTER_HIT <= start + length + 4.0:
        end = float(time[hits[0]]) + AFTER_HIT
        falling = np.flatnonzero((height[:, names.index("torso")] < GOING_DOWN) & (time > start))
        release = float(time[falling[0]]) - BEFORE_RELEASE
        return max(start, end - length), end, release

    contacts = touchdowns(time, height[:, names.index("foot_right")])
    contacts += touchdowns(time, height[:, names.index("foot_left")])
    contacts = [t for t in contacts if t > start + 0.5]
    if contacts:
        end = min(contacts, key=lambda t: abs(t - (start + length))) + 1.0 / fps
        return start, end, None
    return start, start + length, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--res", default="640x360")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--shot", help="generate one shot by its two-digit ID")
    args = parser.parse_args()

    plan = json.loads((HERE / "film.json").read_text())
    shots = plan["shots"]
    if args.shot and args.shot not in {shot["id"] for shot in shots}:
        parser.error(f"unknown shot {args.shot!r}")
    GENERATED.mkdir(exist_ok=True)
    previous_run = shots[0]["run"]
    names = []
    for shot in shots:
        run = shot["run"]
        body_changed = run != previous_run
        previous_run = run
        if args.shot and shot["id"] != args.shot:
            continue
        poses = ASSETS / "rollouts" / f"{shot['id']}.npz"
        with np.load(poses) as rollout:
            t0, t1, release = cut(rollout, shot.get("start", 0.0), shot["length"], args.fps)
        name = f"shot-{shot['id']}"
        command = [
            sys.executable, str(HERE / "make_scene.py"), str(poses), name,
            "--t0", f"{t0:.4f}", "--t1", f"{t1:.4f}", "--res", args.res, "--fps", str(args.fps),
            "--metrics", str(ASSETS / "metrics" / f"{run}.json"), "--step", str(shot["step"]),
            "--body", plan["bodies"][run], "--tail-frames", str(shot.get("tail_frames", 0)),
        ]
        if body_changed:
            command.append("--body-new")
        if release is not None:
            command += ["--release", f"{release:.4f}"]
        if "caption" in shot:
            command += ["--caption", shot["caption"], "--caption-at", str(shot.get("caption_at", 0.0))]
        subprocess.run(command, check=True)
        names.append(name)

    if not args.shot:
        (GENERATED / "shots.txt").write_text("".join(f"{name}\n" for name in names))


if __name__ == "__main__":
    main()
