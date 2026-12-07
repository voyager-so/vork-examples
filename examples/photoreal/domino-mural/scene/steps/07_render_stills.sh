(cd render_stage
set -e
mkdir -p renders/hero_stills_v2
for pair in "01_spiral_ignition:1.4" "02_four_lane_race_stairs:3.8" "03_domino_wall_collapse:5.1" "04_gallery_wave_reveal:11.5" "05_topdown_sunrise_mural:17.0"; do
  name="${pair%%:*}"
  t="${pair##*:}"
  echo "=== V2 HERO STILL $name at t=$t (96 fixed samples) ==="
  vork render play.json --at "$t" --out "renders/hero_stills_v2/${name}.png" --profile profiles/film_path.json --set samples=96
done
ls -lh renders/hero_stills_v2/*.png
)
