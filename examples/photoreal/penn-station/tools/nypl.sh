set -eu
url=https://old-digitalcollections.nypl.org/items/931a85d0-9992-013a-0d12-0242ac110003
echo "- [Berenice Abbott, Penn. Station, Interior, NYPL]($url) • date unverified" >>refs/catalogue.md
curl -A StationResearch -fsSL --max-time 8 'https://images.nypl.org/index.php?id=NYC51_r3&t=w' -o refs/Abbott.jpg
