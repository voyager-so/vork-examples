// Lean every tuft with the gust that is passing over it (closed form, stateless).
import vork;
struct Inputs { float3 wind = float3(1., 0., 0.); };
void compute(ComputeContext ctx, Inputs inputs) {
    uint i = ctx.id.x;
    float4 b = base_load(i);          // x, z, yaw, phase
    float2 wd = normalize(inputs.wind.xz);
    float wave = sin(dot(b.xy, wd) * .35 - ctx.time * 5.5 + sin(dot(b.xy, float2(-wd.y, wd.x)) * .21) * 2.);
    float lean = .30 + .26 * wave + .07 * sin(ctx.time * 11. + b.w * 6.28);
    // rotation: yaw about Y, then lean about the horizontal axis across the wind
    float3 ax = float3(wd.y, 0., -wd.x);
    float4 ql = float4(ax * sin(lean * .5), cos(lean * .5));
    float4 qy = float4(0., sin(b.z * .5), 0., cos(b.z * .5));
    float4 q = float4(ql.w * qy.xyz + qy.w * ql.xyz + cross(ql.xyz, qy.xyz), ql.w * qy.w - dot(ql.xyz, qy.xyz));
    rotation_store(i, normalize(q));
}
