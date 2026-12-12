import re, subprocess, concurrent.futures as cf, json


def fetch(url, path):
    return (
        subprocess.call(["curl", "-A", "StationResearch", "--max-time", "75", "-fsSL", url, "-o", path])
        == 0
    )


def commons(x):
    url = "https://upload.wikimedia.org/" + x.split("org/")[1].rsplit("/", 1)[0].replace("/thumb/", "/")
    name = url.split("/")[-1]
    if fetch(url, "refs/" + name):
        return f"- [Commons — {name}]({url}) • date unverified"


def loc(id):
    url = f"https://www.loc.gov/item/{id}/"
    path = "generated/" + id + ".json"
    if not fetch(url + "?fo=json", path):
        return
    j = json.load(open(path))["item"]
    for i, u in enumerate(j.get("image_url", [])):
        if "v.jpg" in u or "r.jpg" in u:
            fetch(u, f"refs/{id}-{i}.jpg")
    return f"- [Library of Congress — {j['title']}]({url}) • {j.get('created_published', j.get('date'))}"


with cf.ThreadPoolExecutor(5) as pool:
    jobs = [pool.submit(loc, x) for x in ["ny0411", "2016815391"]]
    if fetch("https://en.wikipedia.org/wiki/Pennsylvania_Station_(1910%E2%80%931963)", "generated/wiki"):
        imgs = re.findall('<img [^>]*?src="([^"]+)', open("generated/wiki").read())
        jobs.extend(
            pool.submit(commons, x)
            for x in imgs
            if "/commons/thumb/" in x and re.search("penn|NYP_LOC|Bromley|Moynihan", x, re.I)
        )
    with open("refs/catalogue.md", "w") as f:
        for job in cf.as_completed(jobs):
            if job.result():
                print(job.result(), file=f, flush=True)
