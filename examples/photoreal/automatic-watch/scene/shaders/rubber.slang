// Moulded fluoro-rubber strap: near-black, satin, with the fine pebble of the mould, and the
// pale dust and specks of lint that such a strap always carries.
import vork;

struct Inputs {
    float3 color = float3(0.012, 0.012, 0.013);
    float roughness = 0.5;
    float dust = 0.012;          // share of the surface carrying pale specks
    float seed = 0.0;
};

uint hash_u(uint x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
float hash_3(int3 c, uint salt) {
    return float(hash_u(hash_u(hash_u(uint(c.x) + salt) ^ (uint(c.y) * 0x85ebca6bU)) ^ (uint(c.z) * 0xc2b2ae35U)) >> 8) * (1.0 / 16777216.0);
}

float value_3d(float3 p, uint salt) {
    float3 fp = floor(p);
    int3 i = int3(fp);
    float3 f = p - fp;
    f = f * f * (3.0 - 2.0 * f);
    float a = lerp(lerp(hash_3(i, salt), hash_3(i + int3(1, 0, 0), salt), f.x), lerp(hash_3(i + int3(0, 1, 0), salt), hash_3(i + int3(1, 1, 0), salt), f.x), f.y);
    float b = lerp(lerp(hash_3(i + int3(0, 0, 1), salt), hash_3(i + int3(1, 0, 1), salt), f.x), lerp(hash_3(i + int3(0, 1, 1), salt), hash_3(i + int3(1, 1, 1), salt), f.x), f.y);
    return lerp(a, b, f.z);
}

Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    float3 p = ctx.rest_position;                 // millimetres
    uint salt = uint(inputs.seed * 977.0) + 5u;
    float footprint = max(length(ctx.rest_position_dx), length(ctx.rest_position_dy));
    // mould pebble: about 60 micrometres, a slope of a few per cent
    float3 q = p / 0.06;
    float e = 0.4;
    float h0 = value_3d(q, salt);
    float3 grad = float3(value_3d(q + float3(e, 0, 0), salt) - h0, value_3d(q + float3(0, e, 0), salt) - h0, value_3d(q + float3(0, 0, e), salt) - h0) / e;
    float w = saturate(0.06 / max(2.5 * footprint, 1e-6));
    float3 n_obj = world_normal_to_object(ctx, ctx.unperturbed_normal);
    float3 nl = normalize(n_obj - (grad - n_obj * dot(grad, n_obj)) * 0.10 * w);
    c.geometry_normal = object_normal_to_world(ctx, nl);
    // handled patches are a little glossier
    float worn = value_3d(p / 3.1 + 11.0, salt + 3u);
    c.specular_roughness = clamp(inputs.roughness - 0.14 * smoothstep(0.55, 0.8, worn) + 0.08 * (1.0 - w), 0.2, 0.9);
    c.specular_ior = 1.5;
    // dust: small pale specks, denser in patches
    float patch = value_3d(p / 4.3 + 3.0, salt + 9u);
    float3 cell = p / 0.045;
    float3 fc = floor(cell);
    float r = hash_3(int3(fc), salt + 17u);
    float3 off = float3(hash_3(int3(fc), salt + 19u), hash_3(int3(fc), salt + 23u), hash_3(int3(fc), salt + 29u));
    float d = length(cell - fc - 0.25 - 0.5 * off);
    float speck = (r < inputs.dust * (0.3 + 2.2 * patch) ? 1.0 : 0.0) * smoothstep(0.34, 0.16, d);
    c.base_color = lerp(inputs.color, float3(0.42, 0.40, 0.37), speck * 0.8);
    return c;
}
