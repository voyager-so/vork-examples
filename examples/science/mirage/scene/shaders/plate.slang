import vork;
struct Inputs { Image image; Image lighting_weight; Image pass_image; };
float3 environment(EnvironmentContext ctx, Inputs i) {
    float3 d=normalize(ctx.direction);
    float2 uv=float2(atan2(d.z,d.x)/6.28318530718+.5, acos(clamp(d.y,-1.,1.))/3.14159265359);
    // Keep the pass silhouette and register the midday sky above it.
    float2 offset=uv-float2(.75,.5);
    float2 framed=float2(.3683,.4966)+offset*float2(6.8,5.7);
    float2 patch=(framed-float2(.21875,.375))*float2(3.2,4.);
    if(ctx.camera && all(patch>.001) && all(patch<.999)) {
        float4 ridge=sample(i.pass_image,patch,ctx);
        float2 skyUV=float2(.661,.448)+offset*float2(6.5,6.);
        float3 sky=sample(i.image,skyUV,ctx).rgb;
        float skyMask=ridge.a;
        return lerp(lerp(ridge.rgb,float3(.62,.54,.44),.10),sky*3.1,skyMask);
    }
    float3 radiance=sample(i.image,uv,ctx).rgb;
    return ctx.camera ? radiance : .36*min(radiance*sample(i.lighting_weight,uv,ctx).r,1.2);
}
