import json, subprocess, concurrent.futures


def get(pair):
    i, files = pair
    x = max((x for x in files if x["mimetype"] != "image/tiff"), key=lambda x: x.get("width", 0))
    url = x["url"]
    name = f"refs/HABS-{i:02}." + url.split(".")[-1]
    if not subprocess.call(
        ["curl", "-A", "StationResearch", "-fsSL", "--max-time", "40", url, "-o", name]
    ):
        return f"- [HABS NY-0411 file {i}]({url}) • {x['type']} • documentation after 1933"


j = json.load(open("generated/ny0411.json"))
with concurrent.futures.ThreadPoolExecutor(3) as pool, open("refs/catalogue.md", "a") as f:
    for r in pool.map(get, enumerate([a for b in j["resources"] for a in b["files"]], 1)):
        if r:
            print(r, file=f)
