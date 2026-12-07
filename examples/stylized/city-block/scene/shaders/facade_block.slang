import vork;
import std.texture;

// Architectural facade & window-core shader (retimed-clock safe: no ctx.time reads)
// Uses live rigid-body displacement & tilt to flicker and permanently black out windows.
struct Inputs {
    Image diff_tex;
    Image rough_tex;
    Image norm_tex;
    Attribute<float3> inst_tr;
    float3 base_tint = float3(0.45, 0.22, 0.16);
    float3 frame_color = float3(0.035, 0.038, 0.045);
    float3 win_color_warm = float3(1.0, 0.64, 0.26);
    float3 win_color_cool = float3(0.70, 0.88, 1.0);
    float win_cool_mix = 0.0;
    float win_luminance = 10.5;
    float win_cols = 2.0;
    float win_rows = 1.0;
    float win_pad_x = 0.06;
    float win_pad_y = 0.07;
    float3 box_size = float3(0.08, 0.055, 0.030);
    float tex_scale = 6.0;
    float lit_prob = 0.78;
    float has_windows = 1.0;
    float seed_offset = 0.0;
};

uint hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float hash11(uint n) {
    return float(hash_u32(n)) * (1.0 / 4294967296.0);
}

Closure surface(ShadingContext ctx, Inputs inputs) {
    float3 lp = ctx.rest_position;
    float3 ln = world_normal_to_object(ctx, ctx.true_normal);
    float3 aln = abs(ln);

    float2 uv;
    float2 dx;
    float2 dy;
    float2 face_uv;
    bool is_side_face = false;
    float face_w = inputs.box_size.x;

    if (aln.z >= aln.x && aln.z >= aln.y) {
        uv = lp.xy * inputs.tex_scale;
        dx = ctx.rest_position_dx.xy * inputs.tex_scale;
        dy = ctx.rest_position_dy.xy * inputs.tex_scale;
        face_uv = float2((lp.x / max(inputs.box_size.x, 1e-4)) + 0.5,
                         (lp.y / max(inputs.box_size.y, 1e-4)) + 0.5);
        is_side_face = true;
    } else if (aln.x >= aln.y) {
        uv = lp.zy * inputs.tex_scale;
        dx = ctx.rest_position_dx.zy * inputs.tex_scale;
        dy = ctx.rest_position_dy.zy * inputs.tex_scale;
        face_uv = float2((lp.z / max(inputs.box_size.z, 1e-4)) + 0.5,
                         (lp.y / max(inputs.box_size.y, 1e-4)) + 0.5);
        face_w = inputs.box_size.z;
        is_side_face = true;
    } else {
        uv = lp.xz * inputs.tex_scale;
        dx = ctx.rest_position_dx.xz * inputs.tex_scale;
        dy = ctx.rest_position_dy.xz * inputs.tex_scale;
        face_uv = float2(0.0, 0.0);
    }

    uint idx = ctx.instance_index;
    uint seed_base = idx * 1973u + uint(inputs.seed_offset * 97.0) + 17u;
    float2 uv_off = float2(hash11(seed_base + 1u), hash11(seed_base + 2u));

    TextureFootprint fp = texture_footprint(uv + uv_off, dx, dy, ctx);
    float3 tex_col = texture_sample(inputs.diff_tex, fp, ctx).rgb;
    float rough_val = texture_sample(inputs.rough_tex, fp, ctx).r;
    float2 var_n;
    float3 n_map = texture_normal(inputs.norm_tex, fp, ctx, float3(0.55, 0.55, 1.0), true, var_n);

    float var_lum = lerp(0.80, 1.16, hash11(seed_base + 3u));
    float var_warm = lerp(0.92, 1.08, hash11(seed_base + 4u));
    float3 tint = inputs.base_tint * float3(var_warm, 1.0, 2.0 - var_warm) * var_lum;
    float edge_grime = lerp(0.80, 1.0, smoothstep(-0.5, 0.25, lp.y / max(inputs.box_size.y, 1e-4)));

    Closure c = {};
    c.base_color = saturate(tex_col * tint * edge_grime);
    c.specular_roughness = clamp(rough_val * 0.75 + 0.15, 0.22, 0.88);
    c.coat_weight = 0.14;
    c.coat_roughness = 0.26;
    c.geometry_normal = n_map;

    if (inputs.has_windows > 0.5 && is_side_face && face_w > 0.025) {
        float cols = max(1.0, round(inputs.win_cols * (face_w / max(inputs.box_size.x, 1e-4))));
        float rows = max(1.0, inputs.win_rows);

        float2 cell_coord = float2(face_uv.x * cols, face_uv.y * rows);
        float2 cell_id = floor(cell_coord);
        float2 cell_uv = frac(cell_coord);

        float px = inputs.win_pad_x;
        float py = inputs.win_pad_y;
        float frame_t = 0.06;

        bool in_outer = (cell_uv.x > px && cell_uv.x < 1.0 - px &&
                         cell_uv.y > py && cell_uv.y < 1.0 - py);
        bool in_glass = (cell_uv.x > px + frame_t && cell_uv.x < 1.0 - px - frame_t &&
                         cell_uv.y > py + frame_t && cell_uv.y < 1.0 - py - frame_t);
        bool in_mullion = (abs(cell_uv.y - 0.52) < 0.024) || (abs(cell_uv.x - 0.50) < 0.020);

        if (in_outer) {
            c.base_color = inputs.frame_color;
            c.specular_roughness = 0.30;
            c.coat_weight = 0.28;
            c.coat_roughness = 0.18;
            c.geometry_normal = ctx.NORMAL;

            if (in_glass && !in_mullion) {
                c.base_color = float3(0.010, 0.014, 0.022);
                c.specular_ior = 1.52;
                c.specular_weight = 1.0;
                c.specular_roughness = 0.03;
                c.coat_weight = 0.92;
                c.coat_ior = 1.52;
                c.coat_roughness = 0.018;

                uint wseed = seed_base + uint(cell_id.x) * 31u + uint(cell_id.y) * 131u + (aln.z > 0.5 ? 7u : 53u);
                float is_lit = (hash11(wseed) < inputs.lit_prob) ? 1.0 : 0.0;

                if (is_lit > 0.5) {
                    float3 cur_pos = read_attribute(inputs.inst_tr, ctx).value;
                    float3 ref_pos = (idx < init_pos_count) ? init_pos_load(idx) : cur_pos;
                    float3 delta = cur_pos - ref_pos;
                    float horiz = length(delta.xz);
                    float drop_ex = max(0.0, (-delta.y) - 0.028);
                    float lift = max(0.0, delta.y);
                    float disp = sqrt(horiz * horiz + drop_ex * drop_ex + lift * lift);
                    float3 up = object_direction_to_world(ctx, float3(0.0, 1.0, 0.0));
                    float tilt = 1.0 - saturate(up.y);

                    // Displacement/tilt driven flicker & blackout (retimed-clock safe, ignores initial <=28mm settling)
                    float disturb = max(disp / 0.014, tilt / 0.016);
                    float power = 1.0;
                    if (disturb > 0.30) {
                        if (disturb >= 1.35) {
                            power = 0.0;
                        } else {
                            float f_prog = saturate((disturb - 0.30) / 1.05);
                            uint d_bucket = uint(floor(disturb * 26.0));
                            float flk = hash11(wseed + d_bucket * 4099u);
                            power = (flk > f_prog * 0.90) ? lerp(1.20, 0.35, f_prog) : 0.0;
                        }
                    }

                    if (power > 0.001) {
                        float room_temp = hash11(wseed + 11u);
                        float3 col = lerp(inputs.win_color_warm, inputs.win_color_cool,
                                          saturate(inputs.win_cool_mix + (room_temp - 0.5) * 0.32));
                        float blind_h = lerp(0.55, 0.92, hash11(wseed + 19u));
                        float blind_mask = (cell_uv.y > blind_h) ? 0.36 : 1.0;
                        float vgrad = lerp(1.15, 0.72, cell_uv.y);
                        float hgrad = 1.0 - 0.25 * abs(cell_uv.x - 0.5) * 2.0;
                        float room_bright = lerp(0.55, 1.25, hash11(wseed + 23u));

                        c.emission_color = col;
                        c.emission_luminance = inputs.win_luminance * room_bright * blind_mask * vgrad * hgrad * power;
                    }
                }
            }
        }
    }

    return c;
}
