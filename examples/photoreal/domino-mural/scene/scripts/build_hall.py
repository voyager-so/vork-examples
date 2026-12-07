import math

DOMINO_SLANG = r'''
import vork;

uint hash_u32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float hash_f(uint x) {
    return float(hash_u32(x) & 0x00ffffffu) / 16777216.0;
}

float value_noise3(float3 p, uint seed) {
    int3 i = int3(floor(p));
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    uint s000 = hash_u32(uint(i.x * 374761393 + i.y * 668265263 + i.z * 2147483647) ^ seed);
    uint s100 = hash_u32(uint((i.x+1) * 374761393 + i.y * 668265263 + i.z * 2147483647) ^ seed);
    uint s010 = hash_u32(uint(i.x * 374761393 + (i.y+1) * 668265263 + i.z * 2147483647) ^ seed);
    uint s110 = hash_u32(uint((i.x+1) * 374761393 + (i.y+1) * 668265263 + i.z * 2147483647) ^ seed);
    uint s001 = hash_u32(uint(i.x * 374761393 + i.y * 668265263 + (i.z+1) * 2147483647) ^ seed);
    uint s101 = hash_u32(uint((i.x+1) * 374761393 + i.y * 668265263 + (i.z+1) * 2147483647) ^ seed);
    uint s011 = hash_u32(uint(i.x * 374761393 + (i.y+1) * 668265263 + (i.z+1) * 2147483647) ^ seed);
    uint s111 = hash_u32(uint((i.x+1) * 374761393 + (i.y+1) * 668265263 + (i.z+1) * 2147483647) ^ seed);
    float n000 = float(s000 & 0xffffu) / 65536.0;
    float n100 = float(s100 & 0xffffu) / 65536.0;
    float n010 = float(s010 & 0xffffu) / 65536.0;
    float n110 = float(s110 & 0xffffu) / 65536.0;
    float n001 = float(s001 & 0xffffu) / 65536.0;
    float n101 = float(s101 & 0xffffu) / 65536.0;
    float n011 = float(s011 & 0xffffu) / 65536.0;
    float n111 = float(s111 & 0xffffu) / 65536.0;
    float nx00 = lerp(n000, n100, f.x);
    float nx10 = lerp(n010, n110, f.x);
    float nx01 = lerp(n001, n101, f.x);
    float nx11 = lerp(n011, n111, f.x);
    return lerp(lerp(nx00, nx10, f.y), lerp(nx01, nx11, f.y), f.z);
}

public struct Inputs {
    public float rough_base = 0.34;
    public float coat_w = 0.16;
    public float coat_r = 0.28;
};

public Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    uint idx = ctx.instance_index;
    float4 tile = tile_colors_load(idx);

    // Per-tile tactile micro-variation (no two physical molded/lacquered tiles are 100% identical)
    float h1 = hash_f(idx * 3u + 11u);
    float h2 = hash_f(idx * 3u + 29u);
    float h3 = hash_f(idx * 3u + 53u);

    // Strictly mask ONLY the flat -Z broad face interior (rest_position.z = -0.004, |x|<=0.0108, |y|<=0.0228)
    // Keeps top edge, side edges, all bevels, and +Z front face 100% plain neutral warm birch/ivory until fallen!
    float z_face = smoothstep(-0.00345, -0.00385, ctx.rest_position.z);
    float in_x   = 1.0 - smoothstep(0.0101, 0.0109, abs(ctx.rest_position.x));
    float in_y   = 1.0 - smoothstep(0.0221, 0.0229, abs(ctx.rest_position.y));
    float is_reveal_face = z_face * in_x * in_y;
    float solid_mode = step(0.5, tile.w);
    float paint_mask = max(is_reveal_face, solid_mode);

    // Subtle edge bevel wear
    float edge_x = smoothstep(0.0102, 0.0119, abs(ctx.rest_position.x));
    float edge_y = smoothstep(0.0222, 0.0239, abs(ctx.rest_position.y));
    float edge_wear = max(edge_x, edge_y);

    // Surface micro-smudge / handling variation on each tile
    float smudge = value_noise3(ctx.rest_position * 140.0 + float3(h1 * 10.0, h2 * 10.0, h3 * 10.0), idx);

    // Plain neutral standing body: warm satin birch-ivory (linear RGB) with gentle tile-to-tile tone shift
    float3 neutral = float3(0.56, 0.52, 0.45) * (0.94 + 0.12 * h1);

    // Vivid satin enamel reveal face color with micro-variation
    float3 enamel = tile.rgb * (0.94 + 0.12 * h2);
    enamel = lerp(enamel, enamel * 1.08 + float3(0.015, 0.015, 0.015), edge_wear * 0.35);

    c.base_color = clamp(lerp(neutral, enamel, paint_mask), float3(0.005), float3(0.95));
    c.specular_ior = 1.48;
    c.specular_roughness = clamp(inputs.rough_base + (h3 - 0.5) * 0.09 + (smudge - 0.5) * 0.08 + edge_wear * 0.05, 0.22, 0.62);
    c.coat_weight = inputs.coat_w * lerp(0.15, 1.0, paint_mask);
    c.coat_roughness = clamp(inputs.coat_r + (smudge - 0.5) * 0.08 + (h2 - 0.5) * 0.05, 0.18, 0.44);
    return c;
}
'''

HALL_FLOOR_SLANG = r'''
import vork;
import std.texture;

public struct Inputs {
    public Image diff_tex;
    public Image nor_tex;
    public Image rough_tex;
    public float tile_scale = 0.45;
    public float darken = 0.52;
};

public Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    // World XZ coordinates for seamless concrete warehouse floor tiling
    float2 p = ctx.POSITION.xz;
    float2 uv = p * inputs.tile_scale;
    float2 uv_big = p * 0.085;
    float2 ddx = float2(0.002, 0.0);
    float2 ddy = float2(0.0, 0.002);
    TextureFootprint fp = texture_footprint(uv, ddx, ddy, ctx);
    TextureFootprint fp_big = texture_footprint(uv_big + float2(0.37, 0.19), ddx * 0.2, ddy * 0.2, ctx);
    TextureFootprint fp_rm  = texture_footprint(uv_big + float2(0.11, 0.63), ddx * 0.2, ddy * 0.2, ctx);

    float3 col = texture_sample(inputs.diff_tex, fp, ctx).rgb;
    float3 col_macro = texture_sample(inputs.diff_tex, fp_big, ctx).rgb;
    float rough_s = texture_sample(inputs.rough_tex, fp, ctx).r;
    float rough_m = texture_sample(inputs.rough_tex, fp_rm, ctx).r;

    // Blend micro & macro concrete stains so there is zero obvious tiling repetition across 14m hall
    float3 base = col * (0.72 + 0.55 * col_macro) * inputs.darken;

    // Subtle concrete slab expansion joints every 3.5 m
    float2 slab = abs(frac((p + float2(1.75, 1.75)) / 3.5) - 0.5) * 3.5;
    float joint = 1.0 - smoothstep(0.004, 0.012, min(slab.x, slab.y));
    base *= (1.0 - 0.48 * joint);

    // Subtle matte chalk perimeter guide box around the domino staging zone (X in [-2.45, +2.45], Z in [-3.2, +3.25])
    float bx = abs(abs(p.x) - 2.45);
    float bz = abs(p.y - 0.025) - 3.225;
    float in_x = step(abs(p.x), 2.46);
    float in_z = step(abs(p.y - 0.025), 3.235);
    float chalk_edge = max(
        (1.0 - smoothstep(0.006, 0.016, bx)) * in_z,
        (1.0 - smoothstep(0.006, 0.016, abs(bz))) * in_x
    );
    float chalk_wear = smoothstep(0.25, 0.65, col.r);
    base = lerp(base, float3(0.45, 0.42, 0.36), chalk_edge * chalk_wear * 0.28);

    // Normal perturbation from concrete normal map
    float3 n_ts = texture_sample(inputs.nor_tex, fp, ctx).xyz * 2.0 - 1.0;
    float3 n_world = normalize(float3(n_ts.x * 0.35, 1.0, n_ts.y * 0.35));

    c.base_color = clamp(base, float3(0.02), float3(0.85));
    c.geometry_normal = n_world;
    c.specular_weight = 0.65;
    c.specular_roughness = clamp(rough_s * 0.52 + rough_m * 0.26 + 0.10 + joint * 0.25, 0.22, 0.88);
    c.coat_weight = 0.08 * (1.0 - joint) * (1.0 - rough_m);
    c.coat_roughness = 0.28;
    return c;
}
'''

TILED_WALL_SLANG = r'''
import vork;
import std.texture;

public struct Inputs {
    public Image diff_tex;
    public Image nor_tex;
    public Image rough_tex;
    public float scale_u = 0.45;
    public float scale_v = 0.45;
    public float3 tint = float3(1.0, 1.0, 1.0);
    public float rough_mul = 0.95;
    public float metalness = 0.0;
};

public Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    float3 n = abs(ctx.NORMAL);
    float2 uv;
    if (n.y > n.x && n.y > n.z) {
        uv = float2(ctx.POSITION.x * inputs.scale_u, ctx.POSITION.z * inputs.scale_v);
    } else if (n.x > n.z) {
        uv = float2(ctx.POSITION.z * inputs.scale_u, ctx.POSITION.y * inputs.scale_v);
    } else {
        uv = float2(ctx.POSITION.x * inputs.scale_u, ctx.POSITION.y * inputs.scale_v);
    }
    TextureFootprint fp = texture_footprint(uv, float2(0.003, 0.0), float2(0.0, 0.003), ctx);
    float3 col = texture_sample(inputs.diff_tex, fp, ctx).rgb * inputs.tint;
    float rgh = texture_sample(inputs.rough_tex, fp, ctx).r * inputs.rough_mul;

    // Subtle vertical grime gradient near floor (0..1.4m) for aged warehouse realism
    float grime = 1.0 - 0.22 * (1.0 - smoothstep(0.0, 1.4, ctx.POSITION.y));
    c.base_color = clamp(col * grime, float3(0.01), float3(0.95));
    c.base_metalness = inputs.metalness;
    c.specular_roughness = clamp(rgh, 0.18, 0.95);
    return c;
}
'''

FILM_FINISH_SLANG = r'''
import vork;

uint hash_u(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

public struct Inputs {
    public float vignette = 0.20;
    public float grain = 0.008;
};

public float4 composite(CompositeContext ctx, Inputs inputs) {
    float2 sz = float2(ctx.size);
    float2 uv = ctx.uv;
    float4 col = compositor_sample(uv);

    // Subtle natural optical lens vignetting (cos^4-like gentle falloff)
    float2 d = (uv - 0.5) * float2(sz.x / sz.y, 1.0);
    float r2 = dot(d, d);
    float vig = 1.0 - inputs.vignette * r2;
    col.rgb *= max(0.55, vig);

    // Very fine subtle film grain (monochromatic, time-seeded per frame)
    uint2 pix = uint2(uv * sz);
    uint frame_seed = uint(max(0.0, ctx.time * 240.0));
    uint h = hash_u(pix.x * 1973u + pix.y * 9277u + frame_seed * 26699u);
    float g = (float(h & 0xffffu) / 65536.0 - 0.5) * 2.0;
    float lum = dot(col.rgb, float3(0.2126, 0.7152, 0.0722));
    float grain_amp = inputs.grain * (0.25 + 0.75 * smoothstep(0.0, 0.35, lum));
    col.rgb = max(float3(0.0), col.rgb + float3(g * grain_amp));
    return col;
}
'''


def build_hall_resources(asset_prefix="scene_assets"):
    """
    Build images, programs, materials, geometry, and nodes for the vast brick-and-steel
    sunlit warehouse / old gymnasium hall with skylights, viewing gallery, and props.
    Hall interior: X in [-7.0, +7.0], Z in [-6.0, +7.5], Y in [0.0, 8.6].
    """
    def rep(path, nc=False):
        d = {"file": path, "wrap_s": "repeat", "wrap_t": "repeat"}
        if nc:
            d["color_space"] = "Non-Color"
        return d

    images = {
        "floor_diff":  rep(f"{asset_prefix}/tex/floor_diff.jpg"),
        "floor_nor":   rep(f"{asset_prefix}/tex/floor_nor.jpg", True),
        "floor_rough": rep(f"{asset_prefix}/tex/floor_rough.jpg", True),
        "brick_diff":  rep(f"{asset_prefix}/tex/brick_diff.jpg"),
        "brick_nor":   rep(f"{asset_prefix}/tex/brick_nor.jpg", True),
        "brick_rough": rep(f"{asset_prefix}/tex/brick_rough.jpg", True),
        "cwall_diff":  rep(f"{asset_prefix}/tex/cwall_diff.jpg"),
        "cwall_nor":   rep(f"{asset_prefix}/tex/cwall_nor.jpg", True),
        "cwall_rough": rep(f"{asset_prefix}/tex/cwall_rough.jpg", True),
        "steel_diff":  rep(f"{asset_prefix}/tex/steel_diff.jpg"),
        "steel_nor":   rep(f"{asset_prefix}/tex/steel_nor.jpg", True),
        "steel_rough": rep(f"{asset_prefix}/tex/steel_rough.jpg", True),
        "oak_diff":    rep(f"{asset_prefix}/tex/oak_diff.jpg"),
        "oak_nor":     rep(f"{asset_prefix}/tex/oak_nor.jpg", True),
        "oak_rough":   rep(f"{asset_prefix}/tex/oak_rough.jpg", True),
        "plank_diff":  rep(f"{asset_prefix}/tex/plank_diff.jpg"),
        "plank_nor":   rep(f"{asset_prefix}/tex/plank_nor.jpg", True),
        "plank_rough": rep(f"{asset_prefix}/tex/plank_rough.jpg", True),
        "sky_hdr":     {"file": f"{asset_prefix}/tex/sky.hdr"},
    }

    programs = {
        "domino_surf": {"source": DOMINO_SLANG},
        "hall_floor":  {"source": HALL_FLOOR_SLANG},
        "tiled_wall":  {"source": TILED_WALL_SLANG},
        "film_finish": {"source": FILM_FINISH_SLANG},
    }

    materials = {
        "floor_mat": {
            "program": "hall_floor",
            "inputs": {
                "diff_tex": {"image": "floor_diff"},
                "nor_tex": {"image": "floor_nor"},
                "rough_tex": {"image": "floor_rough"},
                "tile_scale": 0.85,
                "darken": 0.50
            }
        },
        "brick_mat": {
            "program": "tiled_wall",
            "inputs": {
                "diff_tex": {"image": "brick_diff"},
                "nor_tex": {"image": "brick_nor"},
                "rough_tex": {"image": "brick_rough"},
                "scale_u": 0.45, "scale_v": 0.45,
                "tint": [0.72, 0.64, 0.58],
                "rough_mul": 0.92, "metalness": 0.0
            }
        },
        "concrete_wall_mat": {
            "program": "tiled_wall",
            "inputs": {
                "diff_tex": {"image": "cwall_diff"},
                "nor_tex": {"image": "cwall_nor"},
                "rough_tex": {"image": "cwall_rough"},
                "scale_u": 0.35, "scale_v": 0.35,
                "tint": [0.58, 0.56, 0.52],
                "rough_mul": 0.95, "metalness": 0.0
            }
        },
        "dark_steel": {
            "program": "tiled_wall",
            "inputs": {
                "diff_tex": {"image": "steel_diff"},
                "nor_tex": {"image": "steel_nor"},
                "rough_tex": {"image": "steel_rough"},
                "scale_u": 0.8, "scale_v": 0.8,
                "tint": [0.22, 0.24, 0.27],
                "rough_mul": 0.62, "metalness": 0.82
            }
        },
        "wood_stairs": {
            "program": "tiled_wall",
            "inputs": {
                "diff_tex": {"image": "oak_diff"},
                "nor_tex": {"image": "oak_nor"},
                "rough_tex": {"image": "oak_rough"},
                "scale_u": 2.4, "scale_v": 2.4,
                "tint": [0.72, 0.58, 0.42],
                "rough_mul": 0.65, "metalness": 0.0
            }
        },
        "gallery_planks": {
            "program": "tiled_wall",
            "inputs": {
                "diff_tex": {"image": "plank_diff"},
                "nor_tex": {"image": "plank_nor"},
                "rough_tex": {"image": "plank_rough"},
                "scale_u": 0.55, "scale_v": 0.55,
                "tint": [0.60, 0.52, 0.42],
                "rough_mul": 0.85, "metalness": 0.0
            }
        },
        "roof_deck": {
            "program": "std/openpbr",
            "inputs": {
                "base_color": [0.09, 0.10, 0.12],
                "specular_roughness": 0.78,
                "base_metalness": 0.25
            }
        },
        "window_glass": {
            "program": "std/openpbr",
            "inputs": {
                "base_color": [0.92, 0.96, 1.0],
                "transmission_weight": 0.96,
                "transmission_color": [0.95, 0.97, 0.98],
                "specular_roughness": 0.04,
                "geometry_thin_walled": True
            }
        },
        "lamp_bulb": {
            "program": "std/openpbr",
            "inputs": {
                "base_color": [1.0, 0.88, 0.68],
                "emission_color": [1.0, 0.80, 0.50],
                "emission_luminance": 28.0
            }
        },
        "tape_yellow": {
            "program": "std/openpbr",
            "inputs": {
                "base_color": [0.72, 0.52, 0.04],
                "specular_roughness": 0.42
            }
        }
    }

    nodes = []

    def box(name, size, pos, mat, rot=None):
        n = {
            "type": "mesh", "name": name,
            "geometry": {"std": "box", "size": [round(s, 4) for s in size]},
            "materials": [mat],
            "translation": [round(p, 4) for p in pos]
        }
        if rot is not None:
            n["rotation"] = rot
        nodes.append(n)

    # 1. FLOOR (16 m x 16 m concrete warehouse floor, top at Y = 0.0)
    # Note: floor node itself is added by main builder so rigid collider binds cleanly to "floor"

    # 2. PERIMETER WALLS (X = +/-7.0, Z = -6.0 and +7.5, height 8.6 m)
    # North end wall (Z = +7.5) — brick with lower concrete dado + vertical pilasters
    box("wall_north_brick", [14.4, 8.6, 0.4], [0.0, 4.3, 7.7], "brick_mat")
    box("wall_north_dado", [14.2, 1.35, 0.12], [0.0, 0.675, 7.46], "concrete_wall_mat")
    # South end wall (Z = -6.0)
    box("wall_south_brick", [14.4, 8.6, 0.4], [0.0, 4.3, -6.2], "brick_mat")
    box("wall_south_dado", [14.2, 1.35, 0.12], [0.0, 0.675, -5.96], "concrete_wall_mat")
    # West wall (X = -7.0, behind viewing gallery)
    box("wall_west_brick", [0.4, 8.6, 14.0], [-7.2, 4.3, 0.75], "brick_mat")
    box("wall_west_dado", [0.12, 1.35, 13.6], [-6.96, 0.675, 0.75], "concrete_wall_mat")

    # East wall (X = +7.0) — TALL INDUSTRIAL FACTORY WINDOWS letting golden afternoon sun rake across the hall!
    # Lower brick spandrel (Y = 0..2.1) and upper header (Y = 6.9..8.6) + 5 massive brick piers creating 4 huge window bays!
    box("wall_east_low", [0.4, 2.1, 14.0], [7.2, 1.05, 0.75], "brick_mat")
    box("wall_east_dado", [0.12, 1.35, 13.6], [6.96, 0.675, 0.75], "concrete_wall_mat")
    box("wall_east_top", [0.4, 1.7, 14.0], [7.2, 7.75, 0.75], "brick_mat")
    pier_zs = [-5.8, -2.5, 0.75, 4.0, 7.3]
    for i, pz in enumerate(pier_zs):
        box(f"wall_east_pier_{i}", [0.48, 4.9, 0.85], [7.15, 4.5, pz], "concrete_wall_mat")
    # Steel window mullions across the 4 East factory window bays (cast crisp architectural shadows!)
    for bi in range(4):
        z0, z1 = pier_zs[bi] + 0.425, pier_zs[bi + 1] - 0.425
        zc = 0.5 * (z0 + z1)
        bw = z1 - z0
        # Horizontal transoms
        for my in (3.2, 4.5, 5.8):
            box(f"win_h_{bi}_{int(my*10)}", [0.08, 0.06, bw], [7.02, my, zc], "dark_steel")
        # Vertical mullions
        for k in (1, 2, 3):
            mz = z0 + bw * k / 4.0
            box(f"win_v_{bi}_{k}", [0.08, 4.8, 0.05], [7.02, 4.5, mz], "dark_steel")

    # Concrete pilasters along West and North walls for architectural rhythm
    for i, pz in enumerate([-4.5, -1.5, 1.5, 4.5]):
        box(f"pilaster_w_{i}", [0.35, 8.6, 0.45], [-6.85, 4.3, pz], "concrete_wall_mat")
    for i, px in enumerate([-4.5, -1.5, 1.5, 4.5]):
        box(f"pilaster_n_{i}", [0.45, 8.6, 0.35], [px, 4.3, 7.35], "concrete_wall_mat")

    # 3. SKYLIGHT ROOF & STEEL TRUSSES (Y = 8.4 m, with 3 HUGE open skylight bays pouring zenith light across the mural!)
    box("roof_west_strip", [2.2, 0.22, 14.4], [-6.1, 8.65, 0.75], "roof_deck")
    box("roof_east_strip", [2.2, 0.22, 14.4], [6.1, 8.65, 0.75], "roof_deck")
    box("roof_band_0", [10.0, 0.22, 2.4], [0.0, 8.65, -4.9], "roof_deck")
    box("roof_band_1", [10.0, 0.22, 0.75], [0.0, 8.65, -0.95], "roof_deck")
    box("roof_band_2", [10.0, 0.22, 0.75], [0.0, 8.65, 3.35], "roof_deck")
    box("roof_band_3", [10.0, 0.22, 2.2], [0.0, 8.65, 6.65], "roof_deck")

    # Steel trusses spanning X across the hall every 2.8 m (at Z = -3.8, -1.0, +1.8, +4.6)
    # Note: leave Z = +1.50 clear directly above mural center for our top-down camera at Y=6.2!
    # Put trusses at Z = -4.0, -0.8, +2.8, +5.6 (framed cleanly around the skylight openings!)
    truss_zs = [-4.0, -0.8, 2.8, 5.6]
    for ti, tz in enumerate(truss_zs):
        # Bottom chord (Y = 7.65) and top chord (Y = 8.45)
        box(f"truss_bot_{ti}", [14.0, 0.14, 0.12], [0.0, 7.65, tz], "dark_steel")
        box(f"truss_top_{ti}", [14.0, 0.14, 0.12], [0.0, 8.45, tz], "dark_steel")
        # Vertical truss struts
        for si, sx in enumerate([-5.2, -3.5, -1.75, 0.0, 1.75, 3.5, 5.2]):
            box(f"truss_v_{ti}_{si}", [0.08, 0.78, 0.08], [sx, 8.05, tz], "dark_steel")
    # Skylight longitudinal purlins
    for pi, px in enumerate([-4.5, -1.5, 1.5, 4.5]):
        box(f"purlin_{pi}", [0.10, 0.14, 13.6], [px, 8.50, 0.75], "dark_steel")

    # 4. ELEVATED VIEWING GALLERY / MEZZANINE along West wall (X in [-7.0, -5.0], Y = 3.5 m, Z in [-5.4, +6.4])
    box("gallery_deck", [2.1, 0.14, 11.8], [-5.95, 3.50, 0.5], "gallery_planks")
    box("gallery_beam", [0.18, 0.26, 11.8], [-4.98, 3.38, 0.5], "dark_steel")
    # Steel support columns under gallery
    for ci, cz in enumerate([-4.5, -1.5, 1.5, 4.5]):
        box(f"gallery_col_{ci}", [0.16, 3.45, 0.16], [-4.98, 1.725, cz], "dark_steel")
    # Safety railing along gallery edge (X = -4.96, Y = 3.57..4.60)
    box("gallery_rail_top", [0.05, 0.05, 11.8], [-4.96, 4.58, 0.5], "dark_steel")
    box("gallery_rail_mid", [0.04, 0.04, 11.8], [-4.96, 4.08, 0.5], "dark_steel")
    for ri, rz in enumerate([-4.8, -3.2, -1.6, 0.0, 1.6, 3.2, 4.8, 6.2]):
        box(f"gallery_post_{ri}", [0.05, 1.05, 0.05], [-4.96, 4.08, rz], "dark_steel")

    # 5. PRACTICAL POLY HAVEN PROPS (authentically dressed along hall perimeter, well clear of dominoes!)
    # 6 Hanging Industrial Lamps suspended from the trusses (unlit daytime warehouse fixtures — no artificial spotlight hot spots!)
    lamp_positions = [(-3.85, -4.0), (3.85, -4.0), (-3.85, -0.8), (3.85, -0.8), (-3.85, 2.8), (3.85, 2.8)]
    for li, (lx, lz) in enumerate(lamp_positions):
        nodes.append({
            "type": "asset", "name": f"lamp_{li}",
            "file": f"{asset_prefix}/props/hanging_industrial_lamp/hanging_industrial_lamp_2k.gltf",
            "translation": [lx, 7.62, lz]
        })

    # Stacked Wooden Crates (empty domino transport crates tucked along perimeter!)
    crate_placements = [
        ("crate_nw_1", [-4.1, 0.008, 5.2], [0, 0.12, 0, 0.992]),
        ("crate_nw_2", [-4.05, 0.358, 5.18], [0, -0.06, 0, 0.998]),
        ("crate_nw_3", [-3.15, 0.008, 5.45], [0, 0.38, 0, 0.925]),
        ("crate_ne_1", [4.6, 0.008, 4.9], [0, -0.22, 0, 0.975]),
        ("crate_ne_2", [4.65, 0.358, 4.88], [0, 0.08, 0, 0.996]),
        ("crate_sw_1", [-4.2, 0.008, -3.5], [0, 0.55, 0, 0.835]),
    ]
    for cname, pos, rot in crate_placements:
        nodes.append({
            "type": "asset", "name": cname,
            "file": f"{asset_prefix}/props/wooden_crate_01/wooden_crate_01_1k.gltf",
            "translation": pos, "rotation": rot
        })

    # Builder's folding wooden stools near the perimeter
    nodes.append({
        "type": "asset", "name": "stool_w1",
        "file": f"{asset_prefix}/props/folding_wooden_stool/folding_wooden_stool_1k.gltf",
        "translation": [-3.4, 0.0, 1.2], "rotation": [0, 0.42, 0, 0.907]
    })
    nodes.append({
        "type": "asset", "name": "stool_e1",
        "file": f"{asset_prefix}/props/folding_wooden_stool/folding_wooden_stool_1k.gltf",
        "translation": [3.8, 0.0, -1.8], "rotation": [0, -0.65, 0, 0.760]
    })

    # Industrial Wall Clock mounted high on the North brick end wall facing -Z!
    nodes.append({
        "type": "asset", "name": "hall_clock",
        "file": f"{asset_prefix}/props/wall_clock/wall_clock_1k.gltf",
        "translation": [0.0, 5.2, 7.46],
        "rotation": [0, 1.0, 0, 0],  # face -Z into the hall!
        "scale": [2.4, 2.4, 2.4]
    })

    # 6. LIGHTING: Pure Natural Daylight — HDR Sky through Skylights + Raking Late-Afternoon Golden Sun!
    nodes.append({
        "type": "light", "name": "env_sky",
        "shape": "environment",
        "energy": 3.4,
        "color": [0.92, 0.96, 1.04],
        "material": {
            "program": "std/environment_image",
            "inputs": {"image": {"image": "sky_hdr"}}
        }
    })
    # Raking golden late-afternoon sun shining from East-North-East (+X, +Y, +Z) through skylights & East factory windows:
    # Hits ONLY plain neutral +Z faces while standing (zero GI color-bleed ghosting!), then illuminates painted faces once fallen!
    nodes.append({
        "type": "light", "name": "sun_key",
        "shape": "sun",
        "energy": 24.0,
        "color": [1.0, 0.89, 0.74],
        "angle": 0.026,
        "translation": [6.8, 11.2, 5.2],
        "target": [0.0, 0.0, 1.3]
    })

    return images, programs, materials, nodes
