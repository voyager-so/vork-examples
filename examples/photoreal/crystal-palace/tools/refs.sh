set -eu
mkdir -p refs
curl -fLsS -A ArchiveStudy -o refs/guide.pdf 'https://upload.wikimedia.org/wikipedia/commons/a/ab/Guide_to_the_Crystal_Palace_and_park_%28IA_guidetocrystalpa00phil_0%29.pdf'
pdftotext -layout refs/guide.pdf refs/guide.txt
