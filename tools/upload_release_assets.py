#!/usr/bin/env python3
"""Verify staged files and upload them to the existing examples asset release."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from fetch_assets import verified

MANIFEST = Path(__file__).with_name("release-assets.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory of staged files named as in release-assets.json")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    files = []
    names = set()
    for asset in manifest["files"]:
        name = asset["file"]
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name) or name.lower() in names:
            raise ValueError(f"invalid or duplicate release filename: {name!r}")
        names.add(name.lower())
        if asset["bytes"] >= 2 * 1024**3:
            raise ValueError(f"{name}: exceeds GitHub's per-file release limit")
        path = args.directory.resolve() / name
        if not verified(path, asset):
            raise ValueError(f"{path}: missing or differs from release-assets.json")
        files.append(str(path))

    repo, tag = manifest["repository"], manifest["tag"]
    result = subprocess.check_output(
        ["gh", "release", "view", tag, "--repo", repo, "--json", "assets"], text=True,
    )
    existing = {asset["name"]: asset for asset in json.loads(result)["assets"]}
    pending = []
    for path, asset in zip(files, manifest["files"]):
        previous = existing.get(asset["file"])
        if previous is None:
            pending.append(path)
        elif previous["size"] != asset["bytes"] or previous.get("digest") != f"sha256:{asset['sha256']}":
            raise ValueError(f"{asset['file']}: existing release asset differs or has no verifiable digest")
    if pending:
        subprocess.run(["gh", "release", "upload", tag, "--repo", repo, *pending], check=True)
    print(f"Uploaded {len(pending)} files. Verified {len(files) - len(pending)} already on {tag}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
