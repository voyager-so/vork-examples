#!/usr/bin/env python3
"""Download assets and build inputs from an example manifest and expand declared ZIPs."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


def relative(name):
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or PureWindowsPath(name).drive
            or "\\" in name or ".." in path.parts or not path.parts):
        raise ValueError(f"expected a relative path inside assets/: {name!r}")
    return Path(*path.parts)


def destination(root, name):
    path = root / relative(name)
    if path.resolve() != path:
        raise ValueError(f"unexpected symlink in asset path: {path}")
    return path


def verified(path, asset):
    if not path.is_file() or path.stat().st_size != asset["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == asset["sha256"]


def open_download(url):
    if urlsplit(url).scheme != "https":
        raise ValueError(f"expected an HTTPS asset URL: {url}")
    request = Request(url, headers={"User-Agent": "vork-examples/1.0"})
    return urlopen(request, timeout=90)


def install(src, path, asset):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "download"
        with part.open("wb") as out:
            shutil.copyfileobj(src, out)
        if not verified(part, asset):
            raise ValueError(f"{asset['file']}: size or SHA-256 differs from example.json")
        part.replace(path)


def unpack(path, root):
    # Only materialize regular files and directories, even on Unix-made ZIPs.
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(path) as archive:
        for entry in archive.infolist():
            output = destination(root, entry.filename)
            if entry.is_dir():
                output.mkdir(parents=True, exist_ok=True)
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                part = Path(tmp) / "member"
                with archive.open(entry) as src, part.open("wb") as out:
                    shutil.copyfileobj(src, out)
                part.replace(output)


def fetch(root, asset):
    path = destination(root, asset["file"])
    if not verified(path, asset):
        with open_download(asset["url"]) as src:
            install(src, path, asset)
    if "unpack_to" in asset:
        unpack(path, destination(root, asset["unpack_to"]))
    print(f"Verified {asset['file']}", flush=True)


def fetch_members(root, url, assets):
    pending = []
    for asset in assets:
        path = destination(root, asset["file"])
        if verified(path, asset):
            print(f"Verified {asset['file']}", flush=True)
        else:
            pending.append((path, asset))
    if not pending:
        return

    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=root) as package:
        with open_download(url) as src:
            shutil.copyfileobj(src, package)
        with ZipFile(package) as archive:
            for path, asset in pending:
                member = asset["zip_member"]
                try:
                    with archive.open(member) as src:
                        install(src, path, asset)
                except KeyError as exc:
                    raise ValueError(f"{asset['file']}: archive member {member!r} missing from {url}") from exc
                print(f"Verified {asset['file']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", type=Path, help="directory containing example.json")
    args = parser.parse_args()
    root = destination(args.example.resolve(), "assets")
    manifest = json.loads((args.example / "example.json").read_text())
    assets = manifest["assets"] + manifest.get("inputs", [])
    paths = set()
    ids = set()
    direct = []
    archives = defaultdict(list)
    for asset in assets:
        if asset["id"] in ids:
            raise ValueError(f"duplicate asset ID: {asset['id']}")
        ids.add(asset["id"])
        for field in ("file", "unpack_to"):
            if field in asset:
                dest = destination(root, asset[field])
                if any(p == dest or p in dest.parents or dest in p.parents for p in paths):
                    raise ValueError(f"overlapping asset paths: {dest}")
                paths.add(dest)
        if "zip_member" in asset:
            if "unpack_to" in asset:
                raise ValueError(f"{asset['file']}: choose either zip_member or unpack_to")
            archives[asset["url"]].append(asset)
        else:
            direct.append(asset)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(fetch, root, asset) for asset in direct]
        jobs.extend(pool.submit(fetch_members, root, url, group) for url, group in archives.items())
        for job in jobs:
            job.result()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, BadZipFile) as exc:
        sys.exit(str(exc))
