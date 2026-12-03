# Techniques

| Technique | Where to look |
| --- | --- |
| Custom fisheye and rolling shutter | In [Critter cam's lens](../examples/photoreal/critter-cam/scene/shaders/fisheye.slang), screen radius sets ray angle for a 150° horizontal field of view. Per-frame yaw, pitch and roll rates turn the ray according to its row. |
| Fog and volumes | The [forest fog shader](../examples/photoreal/critter-cam/scene/shaders/fog.slang) reduces density with height. A box encloses the run and climb. Forward scattering makes the low sun visible between the trees. |
| Alpha-cut foliage | [Critter cam preparation](../examples/photoreal/critter-cam/scene/prep.py) finds connected regions in opacity atlases. The [generator](../examples/photoreal/critter-cam/scene/gen.py) bends cards, assigns the matching colour and opacity coordinates, and instances them across the floor and canopy. |
| Displacement baking | The [oak mesh builder](../examples/photoreal/critter-cam/scene/trees.py) samples bark height at the same UVs as the colour map and displaces the trunk vertices. This gives the bark a silhouette when the lens passes within centimetres. |
| HDRI and directional sun | [Critter cam](../examples/photoreal/critter-cam/) caps the bright sky texels, softens the horizon and places a sun using the HDR's measured colour, size and irradiance. The final direction is chosen for the climb. |
| Instancing | The [forest generator](../examples/photoreal/critter-cam/scene/gen.py) places seeded variations of fourteen branching tree designs, leaf cards and scan meshes throughout the shot. |
| Pseudo-3D pixel art | [Miami chase](../examples/stylized/miami-chase/) projects the road and sprites in a 384 × 216 compositor pass, then scales each pixel to a 5 × 5 block. |
| Macro depth of field | [Macro moss](../examples/photoreal/macro-moss/) animates focus and aperture on a 24 mm camera. One continuous move pulls focus from a drop to the spore capsules, then rides over a curled leaf. [Macro insects](../examples/photoreal/macro-insects/) uses a 100 mm lens and a nine-bladed aperture. |
| FFT ocean | [Ocean](../examples/photoreal/ocean/) combines a wind spectrum and swell across four FFT cascades. A per-frame CPU bake builds the sea mesh, buoyant boat poses, foam and an inner scattering volume. |
| Sun shafts and dust | [Workshop sunbeam](../examples/photoreal/workshop-sunbeam/) layers a room-sized haze, a beam-aligned volume and instanced motes. A clearing in the alpha-cut foliage lets direct light reach the middle of the window. |
| Depth of field and light linking | The [workshop generator](../examples/photoreal/workshop-sunbeam/scene/gen.py) pulls focus from the fog to the watch and links a warm fill to the room surfaces. |
| Time-driven instance placement | [Sakura storm](../examples/stylized/sakura-storm/) computes petal placements and grass rotations from the current frame time. A shot can start at any frame. |
| Cel shading and ink | [Sakura storm's terrain shader](../examples/stylized/sakura-storm/scene/shaders/terrain.slang) selects flat tones from direct light. The [ink pass](../examples/stylized/sakura-storm/scene/shaders/comp_ink.slang) draws outlines from depth, normals and object IDs. |
| Gravitational lensing | [Black-hole transit](../examples/science/black-hole-transit/) uses an authored propagation shader to bend rays through an accretion disk and around a black hole. |
| Thermal refraction | [Mirage](../examples/science/mirage/) bends rays through the refractive-index gradient of hot air above asphalt. A moving camera reveals how the inverted image changes with distance. |
| Hair and fur | The [honey bee generator](../examples/photoreal/macro-insects/scene/gen.py) samples roots on textured triangles and writes combed curves with per-vertex widths for `std/hair`. |
| Thin-film shading | [Macro insects](../examples/photoreal/macro-insects/) uses a per-vertex shell mask for the beetle and procedural veins for the bee wings. |
| Posed characters | [Heist’s crew](../examples/photoreal/heist/scene/crew.py) fits clothing to shaped bodies and poses the skeleton. The carry pose places the crate from the character’s wrists. |
| Wet pavement | [Heist’s textures](../examples/photoreal/heist/scene/textures.py) darken the asphalt, remap roughness and draw a separate puddle mask. |
| Depth-based finishing | [Heist’s grade shader](../examples/photoreal/heist/scene/shaders/grade.slang) reads the depth channel to blend in haze after bloom. |
| Procedural character rigs | [Fable characters](../examples/stylized/fable-characters/) builds five skinned characters from a shared kit. The loops show two-bone IK, joint-weighted wings and wind-driven cloth. |
| Skinning and physics playback | [Learning to walk](../examples/science/learning-to-walk/) fits a scanned skeleton and skin to a simulated humanoid, then turns MuJoCo poses into joint tracks and overlays a training readout. |
| Tilt-shift lens | [Small Hours' camera program](../examples/stylized/small-hours/scene/shaders/tiltcam.slang) is a thin lens whose plane of focus swings about the camera's horizontal axis, so a single band across a model town stays sharp from edge to edge while the foreground and background blur. |
| Clock-driven time-lapse | [Small Hours' timeline](../examples/stylized/small-hours/scene/timeline.py) keys the sun, sky, exposure, window and lamp switch-on times and the tower clock from one clock, and steps cars and crowds every few frames like a real time-lapse. |
| Saturation before a display transform | [Small Hours' grade](../examples/stylized/small-hours/scene/shaders/grade.slang) lifts saturation in scene-linear light, then applies Blender's AgX Punchy look from a bundled table. |
