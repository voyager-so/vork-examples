#!/usr/bin/env python3
"""Rebuild the example index, README gallery and per-example asset credits."""
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- gallery:start -->"
END = "<!-- gallery:end -->"
LICENCES = {
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY-3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
}


def credits(data):
    lines = [f"# {data['title']} credits", ""]
    if not data["assets"]:
        lines.append("This example uses no external assets.")
        return "\n".join(lines) + "\n"
    seen = set()
    for asset in data["assets"]:
        licence = asset["license"]
        link = LICENCES.get(licence)
        if licence == "fal-generated":
            link = asset["terms_url"]
        if licence in {"MIT", "CMU motion capture"}:
            link = asset["license_url"]
        if licence == "CC-BY":
            link = asset["license_url"]
            licence = "CC BY (version unspecified)"
        if not link:
            raise ValueError(f"unrecognised asset licence {licence!r} for {asset['file']}")
        source = asset["source"]
        attribution = asset["attribution"].replace(f" ({source})", "").removesuffix(f", {source}")
        if asset["creator"] not in attribution:
            attribution += f" · {asset['creator']}"
        line = f"- {attribution}. [Source]({source}) · [{licence}]({link})"
        if asset.get("modifications"):
            line += f" · Modified: {asset['modifications']}."
        if line not in seen:
            seen.add(line)
            lines.append(line)
    return "\n".join(lines) + "\n"


def main():
    entries = []
    slugs = set()
    for path in sorted(ROOT.glob("examples/*/*/example.json")):
        data = json.loads(path.read_text())
        folder = path.parent
        if (data["category"], data["slug"]) != (folder.parent.name, folder.name):
            raise ValueError(f"{path}: category and slug must match the directory")
        if data["slug"] in slugs:
            raise ValueError(f"duplicate slug: {data['slug']}")
        slugs.add(data["slug"])
        posters = [folder / f"media/poster.{extension}" for extension in ("jpg", "png")]
        present = [poster for poster in posters if poster.is_file()]
        if len(present) != 1:
            raise ValueError(f"{folder}: expected exactly one media/poster.jpg or media/poster.png")
        poster = present[0]
        entry = {k: data[k] for k in ("slug", "title", "category", "tags")}
        entry["poster"] = poster.relative_to(ROOT).as_posix()
        if "clip" in data.get("media", {}):
            clip = folder / data["media"]["clip"]
            if not clip.is_file():
                raise FileNotFoundError(clip)
            entry["clip"] = clip.relative_to(ROOT).as_posix()
        if "shots" in data:
            shot_ids = set()
            entry["shots"] = []
            for shot in data["shots"]:
                if shot["id"] in shot_ids:
                    raise ValueError(f"{path}: duplicate shot ID: {shot['id']}")
                shot_ids.add(shot["id"])
                poster = folder / shot["media"]["poster"]
                if not poster.is_file():
                    raise FileNotFoundError(poster)
                media = {"poster": poster.relative_to(ROOT).as_posix()}
                if "clip" in shot["media"]:
                    clip = folder / shot["media"]["clip"]
                    if not clip.is_file():
                        raise FileNotFoundError(clip)
                    media["clip"] = clip.relative_to(ROOT).as_posix()
                entry["shots"].append({"id": shot["id"], "title": shot["title"], "media": media})
        entries.append(entry)
        text = credits(data)
        notices = folder / "NOTICES.md"
        if notices.is_file():
            text += "\n" + notices.read_text()
        (folder / "CREDITS.md").write_text(text)
    gallery = ["<table>"]
    for i in range(0, len(entries), 3):
        gallery.append("<tr>")
        for entry in entries[i:i + 3]:
            title = escape(entry["title"])
            poster = escape(entry["poster"])
            folder = escape(str(Path(entry["poster"]).parents[1]))
            gallery.append(f'<td><a href="{folder}"><img src="{poster}" alt="{title}" '
                           f'width="320"><br>{title}</a></td>')
        gallery.append("</tr>")
    gallery.append("</table>")
    readme = ROOT / "README.md"
    before, rest = readme.read_text().split(START)
    _, after = rest.split(END)
    readme.write_text(before + START + "\n" + "\n".join(gallery) + "\n" + END + after)
    (ROOT / "index.json").write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
