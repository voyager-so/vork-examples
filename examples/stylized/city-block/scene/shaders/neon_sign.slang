import vork;

// Breakable rigid-body neon sign & storefront marquee shader (retimed-clock safe).
// Glows vividly in cyan, magenta, or emerald while mounted; flickers and goes dark on impact
struct Inputs {
    Attribute<float3> inst_tr;
    float3 housing_color = float3(0.04, 0.045, 0.055);
    float3 neon_color = float3(0.08, 0.92, 1.0);
    float neon_luminance = 26.0;
    float3 box_size = float3(0.022, 0.12, 0.016);
    float pattern_mode = 0.0; // 0 = vertical hotel bars, 1 = horizontal marquee sign, 2 = striped glowing awning/bodega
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

    uint idx = ctx.instance_index;
    float3 cur_pos = read_attribute(inputs.inst_tr, ctx).value;
    float3 ref_pos = (idx < init_pos_count) ? init_pos_load(idx) : cur_pos;
    float3 delta = cur_pos - ref_pos;
    float horiz = length(delta.xz);
    float drop_ex = max(0.0, (-delta.y) - 0.016);
    float lift = max(0.0, delta.y);
    float disp = sqrt(horiz * horiz + drop_ex * drop_ex + lift * lift);
    float3 up = object_direction_to_world(ctx, float3(0.0, 1.0, 0.0));
    float tilt = 1.0 - saturate(up.y);

    float disturb = max(disp / 0.014, tilt / 0.018);
    float power = 1.0;
    if (disturb > 0.25) {
        if (disturb >= 1.40) {
            power = 0.0;
        } else {
            float fp = saturate((disturb - 0.25) / 1.15);
            uint b = uint(floor(disturb * 30.0)) + idx * 97u + uint(inputs.seed_offset * 19.0);
            power = (hash11(b) > fp * 0.88) ? lerp(1.3, 0.3, fp) : 0.0;
        }
    }

    Closure c = {};
    c.base_color = inputs.housing_color;
    c.base_metalness = 0.65;
    c.specular_roughness = 0.28;
    c.coat_weight = 0.5;
    c.coat_roughness = 0.12;

    if (aln.z > 0.6 || aln.x > 0.6) {
        float u = (aln.z > 0.6) ? (lp.x / max(inputs.box_size.x, 1e-4) + 0.5)
                                : (lp.z / max(inputs.box_size.z, 1e-4) + 0.5);
        float v = (lp.y / max(inputs.box_size.y, 1e-4) + 0.5);

        bool on_tube = false;
        if (inputs.pattern_mode < 0.5) {
            // Vertical sign border + stacked letter strokes
            bool border = (u > 0.08 && u < 0.92 && v > 0.04 && v < 0.96) &&
                          (u < 0.16 || u > 0.84 || v < 0.08 || v > 0.92);
            float row = frac(v * 5.0);
            bool glyph = (u > 0.26 && u < 0.74 && row > 0.24 && row < 0.76) &&
                         (abs(row - 0.5) < 0.11 || abs(u - 0.34) < 0.08 || abs(u - 0.66) < 0.08);
            on_tube = border || glyph;
        } else if (inputs.pattern_mode < 1.5) {
            // Horizontal marquee frame + glowing letter band
            bool border = (u > 0.04 && u < 0.96 && v > 0.10 && v < 0.90) &&
                          (u < 0.08 || u > 0.92 || v < 0.22 || v > 0.78);
            float col = frac(u * 7.0);
            bool glyph = (v > 0.32 && v < 0.68 && col > 0.18 && col < 0.82);
            on_tube = border || glyph;
        } else {
            // Glowing storefront sign band
            on_tube = (u > 0.06 && u < 0.94 && v > 0.16 && v < 0.84);
        }

        if (on_tube) {
            c.base_color = inputs.neon_color * 0.25;
            c.base_metalness = 0.0;
            c.specular_roughness = 0.06;
            c.coat_weight = 0.95;
            c.coat_roughness = 0.02;
            c.emission_color = inputs.neon_color;
            c.emission_luminance = inputs.neon_luminance * power;
        }
    }

    return c;
}
