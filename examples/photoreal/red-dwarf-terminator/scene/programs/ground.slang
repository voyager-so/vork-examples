// The valley floor and everything it becomes: silt, basalt sand, gravel and cobbles from scans,
// wetted near water, crusted with salt above the waterline, slimed with microbial mat at it,
// frosted wherever the star never reaches.
// Per-vertex fields from 35_ground.py: m0 = (wet, salt, grain, mat), m1 = (frost, lit, rust, veg).
import vork;
import std.texture;
import std.vector;
import tn_common;

struct Inputs {
    Attribute<float4> m0;
    Attribute<float4> m1;
    Image silt_d; Image silt_n; Image silt_r;
    Image sand_d; Image sand_n; Image sand_r;
    Image gravel_d; Image gravel_n; Image gravel_r;
    Image cobble_d; Image cobble_n; Image cobble_r;
    Image salt_d; Image salt_n;
    Image frost_d; Image frost_n;
    float4 sizes = float4(4.0, 4.0, 2.0, 2.16);      // tile sizes in metres: silt, sand, gravel, cobble
    float normal_strength = 1.0;
};

struct Layer { float3 color; float rough; float3 normal; };

Layer take(Image d, Image n, Image r, float size, ShadingContext ctx, float strength) {
    float2 uv = ctx.POSITION.xz / size;
    TextureFootprint f = texture_footprint(uv, ctx.position_dx.xz / size, ctx.position_dy.xz / size, ctx);
    Layer L;
    L.color = texture_sample(d, f, ctx).rgb;
    L.rough = texture_sample(r, f, ctx).r;
    float2 variance;
    L.normal = texture_normal(n, f, ctx, float3(strength, strength, 1.0), true, variance);
    return L;
}

Closure surface(ShadingContext ctx, Inputs i) {
    float4 m0 = read_attribute(i.m0, ctx).value;
    float4 m1 = read_attribute(i.m1, ctx).value;
    float wet = saturate(m0.x), salt = saturate(m0.y), grain = saturate(m0.z), mat = saturate(m0.w);
    float frost = saturate(m1.x), rust = saturate(m1.z), veg = saturate(m1.w);
    float3 P = ctx.POSITION;
    float3 N = normalize(ctx.NORMAL);
    float steep = 1.0 - smoothstep(0.55, 0.9, N.y);

    // patch noise breaks the mask edges and the tiling
    float n_lo = tn_fbm(P * 0.07, 4);
    float n_mid = tn_fbm(float3(P.x * 0.9, P.y, P.z * 2.4), 4);        // streaked along the wind
    float n_hi = tn_fbm(P * 9.0, 3);
    float g = saturate(grain + 0.10 * (n_mid - 0.5) + 0.05 * (n_hi - 0.5));

    float ws = 1.0 - smoothstep(0.08, 0.30, g);
    float wa = smoothstep(0.08, 0.30, g) * (1.0 - smoothstep(0.42, 0.60, g));
    float wg = smoothstep(0.42, 0.60, g) * (1.0 - smoothstep(0.74, 0.90, g));
    float wc = smoothstep(0.74, 0.90, g);

    float3 color = float3(0.0); float rough = 0.0; float3 normal = float3(0.0);
    float s = i.normal_strength;
    if (ws > 0.002) {
        Layer L = take(i.silt_d, i.silt_n, i.silt_r, i.sizes.x, ctx, s);
        color += ws * tn_desaturate(L.color, 0.35) * float3(0.78, 0.77, 0.76); rough += ws * L.rough; normal += ws * L.normal;
    }
    if (wa > 0.002) {
        Layer L = take(i.sand_d, i.sand_n, i.sand_r, i.sizes.y, ctx, s);
        color += wa * tn_desaturate(L.color, 0.6) * 0.85; rough += wa * L.rough; normal += wa * L.normal;
    }
    if (wg > 0.002) {
        Layer L = take(i.gravel_d, i.gravel_n, i.gravel_r, i.sizes.z, ctx, s);
        color += wg * tn_desaturate(L.color, 0.75) * 0.62; rough += wg * L.rough; normal += wg * L.normal;
    }
    if (wc > 0.002) {
        Layer L = take(i.cobble_d, i.cobble_n, i.cobble_r, i.sizes.w, ctx, s);
        color += wc * tn_desaturate(L.color, 0.7) * 0.55; rough += wc * L.rough; normal += wc * L.normal;
    }
    float relief = tn_luma(color);                      // bright grains stand proud in most scans
    color *= 0.82 + 0.36 * n_lo;
    // bare basalt on steep ground: stacked flows, each a tier of columns over a rubbly base, stained and streaked
    float cliff_h = 0.0;
    if (steep > 0.01) {
        float warp = 3.0 * tn_fbm(float3(P.x * 0.011, 0.0, P.z * 0.011), 3);
        float tier = (P.y + warp) / 11.3;                              // one flow about every eleven metres
        float ft = frac(tier);
        float flow_id = tn_unit(tn_hash(uint(int(floor(tier)) + 4096), 7u, 3u));
        float rubble = smoothstep(0.0, 0.08, ft) * (1.0 - smoothstep(0.16, 0.26, ft));     // the vesicular base of each flow
        float columns = tn_fbm(float3(P.x * 1.9, P.y * 0.05, P.z * 1.9), 3);               // vertical jointing
        float fine = tn_fbm(float3(P.x * 0.6, P.y * 3.0, P.z * 0.6), 3);
        float3 rock = float3(0.036, 0.034, 0.037) * (0.55 + 0.9 * flow_id) * (0.6 + 0.8 * columns);
        rock = lerp(rock, float3(0.085, 0.060, 0.045) * (0.6 + 0.8 * fine), rubble * 0.8);            // oxidised flow tops and bases
        float streak = smoothstep(0.55, 0.8, tn_fbm(float3(P.x * 0.35, P.y * 0.02, P.z * 0.35), 3)) * smoothstep(0.3, 0.7, fine);
        rock = lerp(rock, float3(0.20, 0.19, 0.18), streak * 0.35);                                  // salt and dust washed down
        color = lerp(color, rock, steep * 0.92);
        rough = lerp(rough, 0.7, steep);
        cliff_h = steep * (0.9 * rubble - 0.5 * smoothstep(0.42, 0.5, columns) + 0.25 * fine);
    }

    // iron staining where seeps reach the surface
    float rw = rust * smoothstep(0.35, 0.7, n_mid + 0.3 * n_hi);
    color = lerp(color, float3(0.30, 0.095, 0.022) * (0.6 + 0.7 * n_hi), rw * 0.8);

    // a crust of life on dry ground that sees the star: specks of rust, black and grey-violet on the grains
    float lit = saturate(m1.y);
    float2 ccell = tn_cells(P.xz * 55.0 + n_mid * 4.0);
    float cw = lit * (1.0 - wet) * smoothstep(0.38, 0.2, ccell.x) * smoothstep(0.45, 0.7, n_mid * 0.6 + n_hi * 0.5 + 0.25 * g);
    float3 ccol = ccell.y < 0.25 ? float3(0.16, 0.055, 0.02) : (ccell.y < 0.7 ? float3(0.018, 0.012, 0.02) : float3(0.09, 0.06, 0.13));
    color = lerp(color, ccol, cw * 0.6);

    // microbial mat at the waterline: near-black, leathery, slick
    float mw = saturate(mat * 1.6 - 0.9 * (1.0 - n_mid) + 0.25);
    float3 mat_col = lerp(float3(0.012, 0.008, 0.014), float3(0.05, 0.012, 0.02), n_hi);
    color = lerp(color, mat_col, mw * 0.92);
    rough = lerp(rough, 0.38, mw);

    // water darkens what it soaks
    float wetk = wet * (0.75 + 0.25 * n_hi);
    color *= lerp(1.0, 0.42, wetk);
    rough = lerp(rough, 0.22, wetk * 0.8);

    // far vegetation is paint (the instanced plants stop before this)
    float vw = veg * smoothstep(0.25, 0.6, n_mid * 0.6 + n_lo * 0.6);
    color = lerp(color, float3(0.016, 0.009, 0.014), saturate(vw * 1.3));

    // salt: efflorescence on what stands proud, polygon crust where it has built up
    if (salt > 0.01) {
        float2 uv = P.xz / 1.5;
        TextureFootprint f = texture_footprint(uv, ctx.position_dx.xz / 1.5, ctx.position_dy.xz / 1.5, ctx);
        float3 sd = texture_sample(i.salt_d, f, ctx).rgb;
        float crack = tn_luma(sd);
        float sw = saturate((salt * 1.7 + 0.5 * (relief * 3.0 - 0.5) + 0.6 * (n_mid - 0.5) - 0.55) * 3.0);
        float3 salt_col = float3(0.60, 0.59, 0.57) * (0.5 + 0.8 * crack);
        float2 variance;
        float3 sn = texture_normal(i.salt_n, f, ctx, float3(1.0, 1.0, 1.0), true, variance);
        color = lerp(color, salt_col, sw * (1.0 - 0.6 * wetk));
        normal = lerp(normal, sn, sw * 0.7);
        rough = lerp(rough, 0.55, sw);
    }

    // hoar frost: it starts as a speckle on the tips of the grains and only closes over where the mask is full
    if (frost > 0.01) {
        float2 uv = P.xz / 2.0;
        TextureFootprint f = texture_footprint(uv, ctx.position_dx.xz / 2.0, ctx.position_dy.xz / 2.0, ctx);
        float3 fd = texture_sample(i.frost_d, f, ctx).rgb;
        // frost-heave polygons: the hoar is thin along the cracks, and nothing holds on a cliff
        float poly = tn_cell_edge(P.xz * 1.3 + float2(n_lo * 2.0, 0.0));
        float crack = smoothstep(0.0, 0.07, poly);
        float cover = saturate(frost * 1.25 + 0.5 * (n_mid - 0.5) + 0.25 * (n_lo - 0.5) + 0.4 * (n_hi - 0.5) + 0.25 * (tn_noise(P * 37.0) - 0.5)) * (0.45 + 0.55 * crack) * (1.0 - steep);
        float grains = 0.45 * tn_noise(P * 260.0) + 0.3 * n_hi + 0.25 * saturate(relief * 3.0);
        float fwt = smoothstep(1.02 - cover, 1.30 - cover, grains + 0.15);
        float2 variance;
        float3 fn = texture_normal(i.frost_n, f, ctx, float3(0.8, 0.8, 1.0), true, variance);
        color = lerp(color, float3(0.58, 0.62, 0.70) * (0.6 + 0.6 * tn_luma(fd)) * (0.75 + 0.5 * tn_noise(P * 90.0)), fwt * 0.92);
        normal = lerp(normal, fn, fwt * 0.4);
        rough = lerp(rough, 0.38, fwt);
    }

    Closure m = {};
    m.base_color = saturate(color);
    m.specular_roughness = clamp(rough, 0.08, 1.0);
    m.specular_ior = 1.5;
    float3 Nf = dot(normal, normal) > 1e-6 ? normalize(normal) : N;
    if (steep > 0.01) {
        // relief on the cliffs from screen-space differences of the same pattern
        float3 Px = P + ctx.position_dx, Py = P + ctx.position_dy;
        float hx = tn_fbm(float3(Px.x * 1.9, Px.y * 0.05, Px.z * 1.9), 3) - tn_fbm(float3(P.x * 1.9, P.y * 0.05, P.z * 1.9), 3);
        float hy = tn_fbm(float3(Py.x * 1.9, Py.y * 0.05, Py.z * 1.9), 3) - tn_fbm(float3(P.x * 1.9, P.y * 0.05, P.z * 1.9), 3);
        float fp = max(length(ctx.position_dx), length(ctx.position_dy));
        Nf = normalize(lerp(Nf, bump(N, ctx.position_dx, ctx.position_dy, -hx, -hy, 1.0, 0.9), steep * (1.0 - smoothstep(0.08, 0.3, fp))));
    }
    m.geometry_normal = Nf;
    m.coat_weight = wetk * 0.85;                       // the water film itself
    m.coat_ior = 1.33;
    m.coat_roughness = 0.06;
    return m;
}
