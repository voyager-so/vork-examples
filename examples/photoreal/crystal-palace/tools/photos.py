import re, subprocess as sp, pathlib

p = pathlib.Path("refs")


def fetch(url, file):
    sp.run(["curl", "-A", "ArchiveStudy", "-fsSL", url, "-o", file], check=True)


fetch("https://en.wikipedia.org/wiki/The_Crystal_Palace", "generated/page")
with open(p / "catalogue.md", "w") as out:
    print(
        "[1854 guide, scanned volume with plans and illustrations](https://upload.wikimedia.org/wikipedia/commons/a/ab/Guide_to_the_Crystal_Palace_and_park_%28IA_guidetocrystalpa00phil_0%29.pdf) via Internet Archive and Wikimedia Commons. See printed description of construction and nave.\n",
        file=out,
    )
    for name in [
        "Crystal_Palace_General_view_from_Water_Temple.jpg",
        "Kristallpalast_Sydenham_1851_aussen.png",
        "Crystal_Palace_Park_-_1857.jpg",
        "Handel_festival_QE4_99.jpg",
        "Crystal_Palace_Company_1907.jpg",
        "Crystal_Palace_fire_1936.jpg",
    ]:
        path = re.search(
            "commons/thumb/(./../" + re.escape(name) + ")/",
            open("generated/page").read(),
        )[1]
        url = "https://upload.wikimedia.org/wikipedia/commons/" + path
        try:
            fetch(url, p / name)
        except sp.CalledProcessError:
            url = (
                "https://upload.wikimedia.org/wikipedia/commons/thumb/"
                + path
                + "/1280px-"
                + name
            )
            fetch(url, p / name)
        print(
            "- Wikimedia Commons ["
            + name
            + "]("
            + url
            + ") — dates as labelled where available, otherwise undated.",
            file=out,
        )
