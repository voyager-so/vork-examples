// Every plant part on the moon: stem walls, node sheaths, strap blades, holdfast fingers,
// growing tips, fibres, cups and brackets. Stems are hollow, so their wall is shaded as a
// thin translucent sheet: backlit, the far wall shadows the near one, the solid diaphragm
// at each node stays dark, and the flutes show as darker plumbing, the way a bamboo culm
// or a horsetail looks against the light.
//   _S0: age (0 fresh .. 1 dead), height fraction, part id, random
//   _S1: stem: distance to nearest node (m), radius (m), rib count, sway weight
//        blade: distance along (m), width (m), fraction along, sway weight
//   _IT (per instance): hue drift, age offset, random, sway phase
import vork;
import gm_noise;

struct Inputs {
    Attribute<float4> s0;
    Attribute<float4> s1;
    Attribute<float4> it;
    float sway = 1.0;          // displacement amplitude scale (0 freezes the forest)
    float wet = 1.0;
    float translucency = 1.0;
};

static const float P_STEM = 0.0, P_SHEATH = 1.0, P_BLADE = 2.0, P_ROOT = 3.0, P_TIP = 4.0, P_FIBRE = 5.0, P_CUP = 6.0, P_SHELF = 7.0, P_UMBRELLA = 8.0;

float3 stem_palette(float age) {
    float3 fresh = float3(0.40, 0.66, 0.30);    // new growth: jade
    float3 mature = float3(0.44, 0.58, 0.30);
    float3 old = float3(0.58, 0.49, 0.24);      // ochre
    float3 dead = float3(0.40, 0.35, 0.28);
    float3 c = lerp(fresh, mature, smoothstep(0.0, 0.4, age));
    c = lerp(c, old, smoothstep(0.45, 0.75, age));
    return lerp(c, dead, smoothstep(0.78, 1.0, age));
}
float3 blade_palette(float age) {
    float3 fresh = float3(0.46, 0.60, 0.16);
    float3 mature = float3(0.22, 0.40, 0.16);
    float3 tired = float3(0.52, 0.42, 0.12);
    float3 dead = float3(0.34, 0.20, 0.09);
    float3 c = lerp(fresh, mature, smoothstep(0.0, 0.35, age));
    c = lerp(c, tired, smoothstep(0.45, 0.72, age));
    return lerp(c, dead, smoothstep(0.75, 0.97, age));
}

Closure surface(ShadingContext ctx, Inputs i) {
    float4 s0 = read_attribute(i.s0, ctx).value;
    float4 s1 = read_attribute(i.s1, ctx).value;
    float4 it = read_attribute(i.it, ctx).value;
    float part = floor(s0.z + 0.5);
    float age = saturate(s0.x + it.y);
    float hf = s0.y, rnd = s0.w;
    float2 uv = ctx.TEXCOORD_0;
    float3 q = ctx.rest_position + it.z * 37.0;          // object space, shifted per plant
    float px = length(ctx.rest_position_dx) + length(ctx.rest_position_dy);   // footprint, metres
    float3 N = normalize(ctx.NORMAL);

    Closure c = {};
    c.geometry_thin_walled = true;
    c.specular_ior = 1.42;
    float3 albedo; float trans = 0.0; float rough = 0.42; float wet = 0.0;
    float3 bump = float3(0.0);

    if (part == P_STEM) {
        float nd = s1.x, radius = s1.y, ribs = s1.z;
        float circ = 6.2832 * radius;
        float2 sm = float2(uv.x * circ, uv.y);              // surface metres: around, along
        float n_patch = gm_fbm3(q * 1.7, 4, 3u);
        float n_fine = gm_fbm2(float2(sm.x * 260.0, sm.y * 9.0), 3, 4u);      // fibre striation
        float a2 = saturate(age + 0.22 * n_patch);
        albedo = stem_palette(a2);
        // flutes: the ribs are thick and carry the plumbing; the membrane between them is thin
        float rib = ribs > 0.5 ? 0.5 + 0.5 * cos(uv.x * 6.2832 * ribs) : 0.5;
        float valley = 1.0 - rib;
        float ridge = smoothstep(0.55, 0.95, rib);
        albedo *= lerp(1.0, 0.72, ridge * (1.0 - 0.4 * a2));
        // vessels: a few darker strands inside each rib, seen through the skin
        float strand = smoothstep(0.75, 1.0, 0.5 + 0.5 * cos(uv.x * 6.2832 * ribs * 3.0)) * ridge;
        albedo *= 1.0 - 0.25 * strand;
        albedo *= 1.0 + 0.16 * n_fine;
        // waxy bloom below each node, dark scarred ring at the node
        float bloom = smoothstep(-0.16, -0.035, nd) * (1.0 - smoothstep(-0.035, -0.012, nd)) * (1.0 - a2 * 0.7);
        albedo = lerp(albedo, float3(0.60, 0.68, 0.56), bloom * 0.35 * (0.6 + 0.4 * gm_noise3(q * 40.0, 5u)));
        float ring = 1.0 - smoothstep(0.008, 0.024, abs(nd));
        albedo = lerp(albedo, float3(0.085, 0.06, 0.04), ring * 0.85);
        // blotches: crusts and algae, densest low down; scars where sheaths were
        float crust = smoothstep(0.52, 0.7, gm_fbm3(q * 5.3, 4, 6u) * 0.5 + 0.5 + 0.25 * (1.0 - hf) - 0.12);
        float3 crust_c = lerp(float3(0.52, 0.55, 0.44), float3(0.62, 0.44, 0.12), step(0.5, gm_worley3(q * 3.0, 7u).z));
        albedo = lerp(albedo, crust_c * (0.7 + 0.5 * gm_noise3(q * 90.0, 8u)), crust * 0.6);
        float necro = smoothstep(0.62, 0.8, gm_fbm3(q * float3(7.0, 1.3, 7.0), 4, 9u) * 0.5 + 0.5) * smoothstep(0.15, 0.6, a2);
        albedo = lerp(albedo, float3(0.10, 0.07, 0.045), necro * 0.8);
        // the foot: splashed, stained, mossed over
        float foot = 1.0 - smoothstep(0.0, 0.7, ctx.rest_position.y + 0.3 * n_patch);
        albedo = lerp(albedo, float3(0.075, 0.085, 0.04) * (0.7 + 0.6 * gm_noise3(q * 55.0, 10u)), foot * 0.75);
        float down = smoothstep(0.25, 0.8, N.y) * smoothstep(0.7, 0.95, age);      // lying dead on the ground
        float rot_moss = down * smoothstep(-0.15, 0.3, gm_fbm3(q * 4.0, 4, 12u));
        albedo = lerp(albedo, float3(0.13, 0.15, 0.04) * (0.6 + 0.8 * gm_noise3(q * 140.0, 13u)) + float3(0.10, 0.07, 0.0) * saturate(gm_fbm3(q * 1.3, 3, 14u)), rot_moss * 0.85);
        trans = lerp(0.92, 0.30, smoothstep(0.3, 1.0, a2)) * (1.0 - 0.8 * rot_moss) * (1.0 - ring * 0.9) * (1.0 - 0.5 * crust) * (1.0 - 0.8 * necro) * (1.0 - 0.7 * foot);
        trans *= lerp(1.0, 0.35, ridge);
        rough = lerp(0.30, 0.6, a2);
        wet = 0.55 + 0.3 * foot;
        // relief the mesh does not carry: fibre ridges, and beads of condensation
        float e = 0.0015;
        float f0 = n_fine, f1 = gm_fbm2(float2((sm.x + e) * 260.0, sm.y * 9.0), 3, 4u);
        float3 T = normalize(cross(N, float3(0.0, 1.0, 0.0)) + float3(1e-5, 0.0, 0.0));   // around the stem
        float fade = saturate(1.5 - px / 0.004);
        bump += T * (f1 - f0) * 0.9 * fade;
        if (px < 0.004) {
            float3 w = gm_worley2(sm * float2(210.0, 150.0), 11u);
            float drop = smoothstep(0.34, 0.05, w.x) * step(0.45, w.z) * (1.0 - a2 * 0.6);
            // a bead bulges: tilt the normal away from the bead centre
            float3 w2 = gm_worley2((sm + float2(0.0006, 0.0)) * float2(210.0, 150.0), 11u);
            float3 w3 = gm_worley2((sm + float2(0.0, 0.0006)) * float2(210.0, 150.0), 11u);
            float3 B = cross(N, T);
            bump += (T * (w2.x - w.x) + B * (w3.x - w.x)) * 14.0 * drop * saturate(2.0 - px / 0.002);
            wet = max(wet, drop);
            rough = lerp(rough, 0.08, drop);
        }
    } else if (part == P_BLADE || part == P_UMBRELLA) {
        if (hf > 0.0) {
            // a parasol membrane: u counts ribs round the stem, v runs from stem to rim
            float v = uv.y;
            float between = 1.0 - abs(2.0 * frac(uv.x) - 1.0);          // 0 on a rib
            float a2 = saturate(age + 0.45 * smoothstep(0.7, 1.0, v + 0.1 * gm_noise3(q * 3.0, 20u)) + 0.18 * gm_fbm3(q * 1.6, 3, 21u));
            albedo = blade_palette(a2) * (0.7 + 0.5 * rnd);
            albedo = lerp(albedo, albedo.grb * float3(0.9, 0.8, 0.6), 0.35 * gm_rand1(rnd * 97.0, 28u));     // some run yellower
            // each plant has its own cast: bluer, yellower, duller
            albedo *= lerp(float3(0.80, 0.95, 1.10), float3(1.18, 1.02, 0.70), saturate(0.5 + it.x * 1.3)) * (0.8 + 0.35 * it.z);
            // veins: the ribs, forking veins between them, a fine net
            float rib = smoothstep(0.10, 0.0, between);
            float fork = smoothstep(0.06, 0.0, abs(frac(uv.x * 2.0 + 0.5 * v) - 0.5)) * smoothstep(0.35, 0.6, v);
            float net = gm_worley2(float2(uv.x * 9.0, v * s1.y * 14.0), 24u).y - gm_worley2(float2(uv.x * 9.0, v * s1.y * 14.0), 24u).x;
            float netline = smoothstep(0.06, 0.0, net) * saturate(1.5 - px / 0.006);
            albedo *= 1.0 - 0.35 * max(rib, 0.6 * fork) - 0.12 * netline;
            // blotches, eaten patches and the browning rim
            float3 sp = gm_worley3(q * 5.0, 23u);
            float spot = smoothstep(0.20, 0.07, sp.x) * step(0.5, sp.z) * smoothstep(0.1, 0.5, a2 + 0.2);
            albedo = lerp(albedo, float3(0.10, 0.06, 0.03), spot * 0.8);
            trans = lerp(0.95, 0.5, smoothstep(0.6, 1.0, a2)) * (1.0 - 0.5 * rib) * (1.0 - 0.6 * spot);
            // (tears and holes are cut in the mesh, not by opacity)
            rough = lerp(0.25, 0.6, a2);
            wet = 0.6 * (1.0 - a2);
        } else {
            // litter: a scrap of membrane on the ground
            albedo = blade_palette(saturate(age));
            trans = 0.4;
            rough = 0.5;
            wet = 0.5;
        }
    } else if (part == P_SHEATH) {
        float a2 = saturate(age + 0.2 * gm_fbm3(q * 14.0, 3, 31u));
        float3 young = float3(0.66, 0.66, 0.40), paper = float3(0.62, 0.48, 0.28), grey = float3(0.40, 0.36, 0.30);
        albedo = lerp(lerp(young, paper, smoothstep(0.1, 0.5, a2)), grey, smoothstep(0.6, 1.0, a2));
        float stri = 0.5 + 0.5 * cos(uv.x * 6.2832 * 46.0 + 3.0 * gm_noise3(q * 20.0, 32u));
        albedo *= 0.78 + 0.3 * stri;
        albedo *= lerp(0.55, 1.1, saturate(s1.z * 1.3));     // darker where it clasps the stem
        trans = 0.9 * (1.0 - 0.3 * a2);
        rough = 0.6;
        wet = 0.2;
    } else if (part == P_ROOT) {
        float n1 = gm_fbm3(q * 22.0, 4, 41u);
        albedo = lerp(float3(0.09, 0.065, 0.04), float3(0.20, 0.15, 0.085), saturate(0.5 + n1)) * (0.8 + 0.4 * rnd);
        float mossy = smoothstep(0.1, 0.45, gm_fbm3(q * 6.0, 3, 42u) + 0.35 * N.y);
        albedo = lerp(albedo, float3(0.10, 0.13, 0.035) * (0.7 + 0.6 * gm_noise3(q * 120.0, 43u)), mossy * 0.75);
        trans = 0.0;
        rough = 0.5;
        wet = 0.75 * (1.0 - mossy * 0.6);
    } else if (part == P_TIP) {
        // spore cone, or the head of a spear: shield-shaped scales in spiral rows
        float2 sc = float2(uv.x * 13.0 + uv.y * 9.0, uv.y * 26.0 - uv.x * 5.0);
        float3 w = gm_worley2(sc, 51u);
        float edge = smoothstep(0.03, 0.14, w.y - w.x);
        float ripe = saturate(age);
        float3 scale_c = lerp(float3(0.48, 0.52, 0.22), float3(0.50, 0.30, 0.12), ripe) * (0.75 + 0.5 * w.z);
        albedo = lerp(float3(0.10, 0.07, 0.04), scale_c, edge);
        // ripe cones gape: pale spore dust in the gaps
        albedo = lerp(albedo, float3(0.72, 0.66, 0.42), (1.0 - edge) * smoothstep(0.6, 0.9, ripe) * 0.7);
        trans = 0.35;
        rough = 0.55;
        wet = 0.3;
        float3 T2 = normalize(cross(N, float3(0.0, 1.0, 0.0)) + float3(1e-5, 0.0, 0.0));
        bump += (T2 * (gm_worley2(sc + float2(0.05, 0.0), 51u).x - w.x) + cross(N, T2) * (gm_worley2(sc + float2(0.0, 0.05), 51u).x - w.x)) * 2.5 * saturate(1.5 - px / 0.01);
    } else if (part == P_FIBRE) {
        albedo = lerp(float3(0.50, 0.42, 0.27), float3(0.28, 0.22, 0.15), saturate(rnd * 1.2 - 0.1 + 0.3 * age));
        trans = 0.5;
        rough = 0.7;
    } else if (part == P_CUP) {
        float inside = s1.x;
        float3 outer = lerp(float3(0.36, 0.42, 0.30), float3(0.50, 0.47, 0.30), age);
        albedo = lerp(outer, float3(0.60, 0.56, 0.42), inside);
        albedo *= 0.75 + 0.45 * gm_noise3(q * 900.0, 61u);                 // granular
        albedo = lerp(albedo, float3(0.30, 0.16, 0.07), smoothstep(0.85, 1.0, hf) * (1.0 - inside) * 0.7);   // brown rim
        trans = 0.45;
        rough = 0.75;
        wet = 0.25;
    } else {   // shelf
        float r = s0.y, upper = s1.z;
        float bands = 0.5 + 0.5 * cos(r * 26.0 + 5.0 * rnd + 2.0 * gm_noise3(q * 30.0, 71u));
        float3 top = lerp(float3(0.42, 0.26, 0.10), float3(0.60, 0.50, 0.30), bands);
        top = lerp(top, float3(0.78, 0.74, 0.60), smoothstep(0.8, 1.0, r));          // pale growing edge
        albedo = lerp(float3(0.66, 0.62, 0.50), top, upper) * (0.85 + 0.3 * gm_noise3(q * 300.0, 72u));
        trans = 0.25;
        rough = 0.65;
        wet = 0.3;
    }

    if (hf <= 0.0 && (part == P_SHEATH || part == P_BLADE || part == P_FIBRE)) {
        // on the ground: sodden and going back to the floor
        float rot = saturate(0.55 + 0.6 * gm_fbm3(q * 2.0, 3, 81u) + 0.5 * (rnd - 0.5));
        albedo = lerp(albedo * float3(0.55, 0.45, 0.33), float3(0.07, 0.05, 0.035), rot * 0.8);
        trans *= 0.35;
        wet = 0.8;
        rough = 0.45;
    }
    trans *= i.translucency;
    c.base_color = saturate(albedo);
    c.subsurface_weight = saturate(trans);
    c.subsurface_color = saturate(albedo * 1.25 + 0.02);
    c.subsurface_scatter_anisotropy = 0.35;
    c.specular_roughness = saturate(rough);
    c.coat_weight = saturate(wet * i.wet) * 0.8;
    c.coat_roughness = 0.12;
    c.coat_ior = 1.33;
    c.geometry_normal = normalize(N + bump);
    return c;
}
