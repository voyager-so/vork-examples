python3 - << 'EOF'
import sys, json, pathlib, numpy as np
sys.path.insert(0, "scripts")
from build_play_scene import assemble_play_scene
from generate_artwork import generate_mural
from build_course import srgb3_to_lin

# Build tile_colors_v2.bin: keep approach colors identical, flip 128x94 mural vertically (r_art = 93 - r)
# so viewing from +Z toward -Z puts sky at top (-Z, r=0) and mirror lake at bottom (+Z, r=93)!
meta = json.loads(pathlib.Path("work/sim_full/course_meta.json").read_text())
N = meta["count"]
m0, m1, mcnt = meta["groups"]["mural"]
m_cols, m_rows = meta["mural_cols"], meta["mural_rows"]
assert mcnt == m_cols * m_rows

cols_arr = np.fromfile("work/sim_full/tile_colors.bin", dtype=np.float32).reshape(N, 4).copy()
mural_srgb = generate_mural(m_cols, m_rows)
for c in range(m_cols):
    for r in range(m_rows):
        idx = m0 + c * m_rows + r
        r_art = (m_rows - 1) - r
        lin = srgb3_to_lin(mural_srgb[r_art, c])
        cols_arr[idx, 0] = lin[0]
        cols_arr[idx, 1] = lin[1]
        cols_arr[idx, 2] = lin[2]
        cols_arr[idx, 3] = 0.0  # bi-face reveal mode!
cols_arr.tofile("render_stage/tile_colors_v2.bin")
print(f"Wrote render_stage/tile_colors_v2.bin ({len(cols_arr)} tiles, mural flipped 180 deg vertically)")

gen = json.loads(pathlib.Path("work/sim_full/take_gen.json").read_text())["generation"]
stats = assemble_play_scene(
    sim_live_path="work/sim_full/sim_live.json",
    take_rel_path="../cache/big-domino/big_domino.vtake",
    generation=gen,
    tile_colors_rel_path="tile_colors_v2.bin",
    tile_count=N,
    out_path="render_stage/play.json",
    asset_prefix="scene_assets",
    resolution=(1920, 1080),
    duration=18.5,
    cuts_frames=(0, 72, 108, 162, 348),
    exposure=-0.35,
    agx_look="medium_high_contrast",
)
print("=== V2 CAMERA HUMAN LIMITS ===")
for s in stats:
    print(f"  {s['shot']:12s} {s['span_s']} | lin={s['max_linear_m_s']:.3f} m/s | ang_vel={s['max_ang_vel_deg_s']:.2f} deg/s | ang_acc={s['max_ang_acc_deg_s2']:.2f} deg/s^2 | roll={s['max_roll_deg']:.3f} deg")
pathlib.Path("work/camera_limits_v2.json").write_text(json.dumps(stats, indent=2))
EOF

(cd render_stage
set -e
vork check play.json --profile profiles/film_path.json
)
