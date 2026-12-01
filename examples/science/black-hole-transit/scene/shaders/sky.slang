// Sample a rotated Solar System Scope Milky Way panorama along the escaped ray.
import vork;
struct Inputs { Image sky; float gain=1.; float contrast=1.; float3 tint=float3(1.); float3 row0=float3(1,0,0); float3 row1=float3(0,1,0); float3 row2=float3(0,0,1); };
float3 environment(EnvironmentContext ctx, Inputs i) {
    let w=normalize(ctx.direction);
    let d=float3(dot(i.row0,w),dot(i.row1,w),dot(i.row2,w));
    let u=dot(d.xz,d.xz)>0. ? atan2(d.z,d.x)/6.283185307179586+.5 : .5;
    let uv=float2(u,acos(clamp(d.y,-1.,1.))/3.141592653589793);
    // Authored grade: contrast about a dim pivot keeps the dust lanes dark and
    // lifts the star clouds; the tint cools the map against the warm planet.
    let rgb=max(sample(i.sky,uv,ctx).rgb,0.);
    let pivot=.05;
    return pivot*pow(rgb/pivot,float3(i.contrast))*i.tint*i.gain;
}
