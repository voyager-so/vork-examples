from pathlib import Path
import subprocess as sp, re, urllib.parse as u

url = "https://commons.wikimedia.org/wiki/Category:Philip_Henry_Delamotte"
s = sp.check_output(["curl", "-fsSL", "-A", "ArchiveStudy", url]).decode()
with open("refs/catalogue.md", "a") as f:
    print(
        "\n## Philip Henry Delamotte via Wikimedia Commons, Sydenham series (1850s, individual dates unverified)",
        file=f,
    )
    for i, path in enumerate(
        dict.fromkeys(re.findall("commons/thumb/(./../[^/]+)/", s))
    ):
        if "Fountains_Abbey" in path:
            continue
        if not re.search("court|crystal|palace|nave|fountain|transept", path, re.I):
            continue
        name = path.split("/")[-1]
        if not name.lower().endswith(".jpg"):
            continue
        target = Path("refs") / f"delamotte{i}.jpg"
        link = (
            "https://upload.wikimedia.org/wikipedia/commons/thumb/"
            + path
            + "/1280px-"
            + name
        )
        if not sp.call(["curl", "-fsSL", "-A", "ArchiveStudy", link, "-o", target]):
            print(
                f"- [{target.name}]({link}) {u.unquote(name).replace('_', ' ')}", file=f
            )
