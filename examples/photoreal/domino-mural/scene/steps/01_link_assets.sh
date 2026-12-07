mkdir -p scene_assets/tex scene_assets/props
SRC="../assets"

# Hardlink only the exact 2K/1K JPEGs, HDR, and glTF props we need (zero extra disk space!)
ln -f "$SRC/polyhaven/concrete_floor_01/concrete_floor_01_diffuse_2k.jpg" scene_assets/tex/floor_diff.jpg
ln -f "$SRC/polyhaven/concrete_floor_01/concrete_floor_01_nor_gl_2k.jpg"  scene_assets/tex/floor_nor.jpg
ln -f "$SRC/polyhaven/concrete_floor_01/concrete_floor_01_rough_2k.jpg"   scene_assets/tex/floor_rough.jpg

ln -f "$SRC/polyhaven/red_brick_03/diff.jpg"   scene_assets/tex/brick_diff.jpg
ln -f "$SRC/polyhaven/red_brick_03/nor_gl.jpg" scene_assets/tex/brick_nor.jpg
ln -f "$SRC/polyhaven/red_brick_03/rough.jpg"  scene_assets/tex/brick_rough.jpg

ln -f "$SRC/polyhaven/concrete_wall_003/diff.jpg"   scene_assets/tex/cwall_diff.jpg
ln -f "$SRC/polyhaven/concrete_wall_003/nor_gl.jpg" scene_assets/tex/cwall_nor.jpg
ln -f "$SRC/polyhaven/concrete_wall_003/rough.jpg"  scene_assets/tex/cwall_rough.jpg

ln -f "$SRC/polyhaven/metal_plate_02/metal_plate_02_diffuse_2k.jpg" scene_assets/tex/steel_diff.jpg
ln -f "$SRC/polyhaven/metal_plate_02/metal_plate_02_nor_gl_2k.jpg"  scene_assets/tex/steel_nor.jpg
ln -f "$SRC/polyhaven/metal_plate_02/metal_plate_02_rough_2k.jpg"   scene_assets/tex/steel_rough.jpg

ln -f "$SRC/polyhaven/oak_veneer_01/diff.jpg"   scene_assets/tex/oak_diff.jpg
ln -f "$SRC/polyhaven/oak_veneer_01/nor_gl.jpg" scene_assets/tex/oak_nor.jpg
ln -f "$SRC/polyhaven/oak_veneer_01/rough.jpg"  scene_assets/tex/oak_rough.jpg

ln -f "$SRC/polyhaven/weathered_brown_planks/diff.jpg"   scene_assets/tex/plank_diff.jpg
ln -f "$SRC/polyhaven/weathered_brown_planks/nor_gl.jpg" scene_assets/tex/plank_nor.jpg
ln -f "$SRC/polyhaven/weathered_brown_planks/rough.jpg"  scene_assets/tex/plank_rough.jpg

ln -f "$SRC/kloofendal_48d_partly_cloudy_1k.hdr" scene_assets/tex/sky.hdr

# Hardlink glTF prop directories cleanly
for p in hanging_industrial_lamp wooden_crate_01 folding_wooden_stool wall_clock; do
  mkdir -p "scene_assets/props/$p/textures"
  for f in "$SRC/polyhaven/$p"/*; do
    [ -f "$f" ] && ln -f "$f" "scene_assets/props/$p/$(basename "$f")"
  done
  for f in "$SRC/polyhaven/$p/textures"/*; do
    [ -f "$f" ] && ln -f "$f" "scene_assets/props/$p/textures/$(basename "$f")"
  done
done

du -sh scene_assets/ scene_assets/tex/ scene_assets/props/
