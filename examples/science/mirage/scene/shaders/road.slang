import vork;
struct Inputs { Image albedo; };
float hash2(float2 p) { return frac(sin(dot(p,float2(12.9898,78.233)))*43758.54); }
float field(float2 p) {
    float2 cell=floor(p), f=frac(p); f=f*f*(3.-2.*f);
    return lerp(lerp(hash2(cell),hash2(cell+float2(1,0)),f.x),
                lerp(hash2(cell+float2(0,1)),hash2(cell+1.),f.x),f.y);
}
Closure surface(ShadingContext c, Inputs i) {
    float2 p=c.POSITION.xz;
    float coarse=field(p*float2(.65,.18));
    float grain=field(p*8.);
    float detail=1.-smoothstep(75.,180.,-p.y);
    float grit=lerp(.5,field(p*117.),detail);
    grain=lerp(.5,grain,.2+.8*detail);
    float rut=abs(abs(p.x)-1.76)-.74;
    float tire=exp(-18.*rut*rut);
    float3 aggregate=sample(i.albedo,c.TEXCOORD_0,c).rgb;
    float3 base=lerp(float3(.20),aggregate,.15+.85*detail)*(.19+.18*coarse+.16*grain)*(1.-.24*tire)*(.78+.44*grit);
    float roughEdge=(grain-.5)*.04;
    float white=1.-smoothstep(.055,.067,abs(abs(p.x)-3.52)+roughEdge);
    float yellow=(1.-smoothstep(.05,.065,abs(p.x)+roughEdge))*step(frac(-p.y/12.),.25);
    float wear=smoothstep(.18,.62,grain+.18*coarse-.22*(1.-grit));
    Closure result=Closure();
    result.base_color=lerp(base,float3(.53,.48,.37),white*wear);
    result.base_color=lerp(result.base_color,float3(.56,.30,.049),yellow*wear);
    result.specular_roughness=.87;
    return result;
}
