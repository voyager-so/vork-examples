from pathlib import Path
import subprocess, concurrent.futures, json


def get(url, path):
    if not Path(path).exists():
        subprocess.run(
            ["curl", "-A", "StationResearch", "-fsSL", "--max-time", "80", url, "-o", path], check=True
        )


def archive(n):
    path = "generated/" + n + ".json"
    url = "https://www.loc.gov/item/" + n + "/"
    get(url + "?fo=json", path)
    j = json.load(open(path))
    d = j["item"]
    links = d.get("image_url", [])
    if links:
        get(links[-1], "refs/" + n + ".jpg")
    return f"- [{d['title']}]({url}) • Library of Congress • {d.get('created_published', d.get('date'))}"


with concurrent.futures.ThreadPoolExecutor(3) as pool:
    for task in [pool.submit(archive, x) for x in ["2004673893", "2016680420", "2017835483"]]:
        try:
            entry = task.result()
            print(entry)
            with open("refs/catalogue.md", "a") as out:
                print(entry, file=out)
        except Exception as exc:
            print(exc)
