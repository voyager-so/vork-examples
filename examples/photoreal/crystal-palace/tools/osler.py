import hashlib, urllib.parse as u, subprocess as sp

name = "The_Crystal_Fountain,_F._&_C._Osler_of_London_and_Birmingham.jpg"
md = hashlib.md5(name.encode()).hexdigest()
s = u.quote(name)
url = f"https://upload.wikimedia.org/wikipedia/commons/thumb/{md[0]}/{md[:2]}/{s}/960px-{s}"
sp.run(["curl", "-fsSL", "-A", "ArchiveStudy", url, "-o", "refs/osler.jpg"], check=True)
with open("refs/catalogue.md", "a") as f:
    print(
        "\n[Osler glass fountain illustration]("
        + url
        + "), Wikimedia Commons. Design reference, configuration at Sydenham uncertain. [London Picture Archive, item 322891](https://www.londonpicturearchive.org.uk/view-item?i=322645) gives 27 ft height for the Sydenham fountain.",
        file=f,
    )
