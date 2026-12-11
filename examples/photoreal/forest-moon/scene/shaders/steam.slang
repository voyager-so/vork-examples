// Steam over hot water: a carrier box sits on a pool, a terrace field or the lake; the
// density hugs a floor height and rises in slow, leaning, tearing columns.
import vork;
import gm_noise;

struct Inputs {
    float density = 0.25;         // peak extinction, per metre
    float floor_y = 0.0;          // world height of the water
    float floor_slope = 0.0;      // drop of the floor per metre toward -Z from floor_z (terrace fields)
    float floor_z = 0.0;
    float layer = 1.2;            // thickness of the dense layer over the water, metres
    float rise = 8.0;             // height the columns reach, metres
    float scale = 1.0;            // size of the billows (1 = pool, 6 = lake bank)
    float3 centre = float3(0.0);  // columns stand around this point (world)
    float radius = 3.0;           // horizontal reach of the source, metres
    float3 wind = float3(0.25, 0.0, -0.1);
    float speed = 0.55;           // upward speed of the columns, m/s
    float edge = 1.0;             // fade at the box faces, in local units of the box half size
    float seed = 0.0;
};

MediumCoefficients medium(MediumContext ctx, Inputs i) {
    float3 p = ctx.world_position;
    float3 l = ctx.position;                       // carrier-local, [-1,1]
    float t = ctx.time;
    float fy = i.floor_y - i.floor_slope * max(i.floor_z - p.z, 0.0);
    float h = p.y - fy;
    // rising, leaning: sample the noise in a frame that moves up and downwind with height
    float3 q = p - i.wind * (t + h / max(i.speed, 0.05) * 0.6);
    q.y -= i.speed * t;
    q = q / i.scale + i.seed * 13.7;
    float billow = saturate(gm_fbm3(q * float3(0.55, 0.38, 0.55), 4, 71u) * 1.7 + 0.42);
    float tear = saturate(gm_fbm3(q * 1.9 + 5.0, 3, 72u) * 1.5 + 0.5);
    float2 r = (p.xz - i.centre.xz - i.wind.xz * (h / max(i.speed, 0.05)) * 0.5) / i.radius;
    float radial = saturate(1.0 - dot(r, r));
    float lay = saturate(1.0 - h / i.layer) * step(0.0, h);
    float col = saturate(1.0 - h / i.rise) * step(0.0, h);
    float d = lay * lay * (0.35 + 0.65 * billow) * radial
            + col * col * billow * billow * tear * radial * 0.6;
    float3 e = (1.0 - abs(l)) / max(i.edge, 1e-3);
    float fade = saturate(min(e.x, e.z)) * saturate(e.y * 1.0 + step(l.y, 0.0));
    float sigma = max(i.density * d * fade, 0.0);
    MediumCoefficients m = {};
    m.scattering = float3(sigma);
    m.absorption = float3(sigma * 0.003);
    m.anisotropy = 0.6;
    return m;
}
