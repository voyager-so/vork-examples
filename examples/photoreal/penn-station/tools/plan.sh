set -eu
for item in c/cc/Pennsylvania_Station_New_York_street_level_floor_plan.png 9/9d/Moynihan_Train_Hall_interior%2C_Dec_27_2022.jpg;do
 url="https://upload.wikimedia.org/wikipedia/commons/thumb/$item/960px-${item##*/}"
 case "$item" in *.png) name=plan.png;; *) name=Moynihan.jpg;; esac
 curl -A StationResearch -fsSL --max-time 20 "$url" -o "refs/$name"
 echo "- [Commons $name]($url)" >> refs/catalogue.md
done
