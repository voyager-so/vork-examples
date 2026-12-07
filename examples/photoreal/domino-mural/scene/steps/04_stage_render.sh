mkdir -p render_stage/profiles render_stage/scene_assets/tex render_stage/scene_assets/props
# Hardlink textures, props, profiles, and tile_colors into render_stage (0 extra disk space!)
for f in scene_assets/tex/*; do
  ln -f "$f" "render_stage/scene_assets/tex/$(basename "$f")"
done
for p in hanging_industrial_lamp wooden_crate_01 folding_wooden_stool wall_clock; do
  mkdir -p "render_stage/scene_assets/props/$p/textures"
  for f in "scene_assets/props/$p"/*; do
    [ -f "$f" ] && ln -f "$f" "render_stage/scene_assets/props/$p/$(basename "$f")"
  done
  for f in "scene_assets/props/$p/textures"/*; do
    [ -f "$f" ] && ln -f "$f" "render_stage/scene_assets/props/$p/textures/$(basename "$f")"
  done
done
for f in profiles/*; do
  ln -f "$f" "render_stage/profiles/$(basename "$f")"
done
ln -f work/sim_full/tile_colors.bin render_stage/tile_colors.bin
ls -lh render_stage/
