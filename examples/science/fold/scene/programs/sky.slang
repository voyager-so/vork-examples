// Lat-long HDR sky turned about +Y, with its sun clamped out (the scene's sun light carries it).
// Longitude follows std/environment_image: u = atan2(z, x) / 2pi + 0.5, v = 0 at +Y.
import vork;

struct Inputs {
    Image sky;
    float yaw = 0.0;                // radians added to the longitude
    float clamp_max = 8.0;          // removes the HDR's own sun and its glow
    float3 tint = float3(1.0, 1.0, 1.0);
    float camera_gain = 1.0;        // extra gain on what the camera sees through openings
};


static const float kPi = 3.14159265;

float3 environment(EnvironmentContext ctx, Inputs i) {
    float3 d = normalize(ctx.direction);
    float phi = atan2(d.z, d.x) + i.yaw;
    float u = phi * (0.5 / kPi) + 0.5;
    u = u - floor(u);
    float v = acos(clamp(d.y, -1.0, 1.0)) / kPi;
    float3 c = sample(i.sky, float2(u, v), ctx).rgb;
    c = min(c, float3(i.clamp_max));
    float gain = ctx.camera ? i.camera_gain : 1.0;
    return c * i.tint * gain;
}
