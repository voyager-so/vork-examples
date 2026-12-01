import vork;
struct Inputs { Image gravel; Image sand; Image normal; };
Closure surface(ShadingContext c, Inputs i) {
    float2 p=c.POSITION.xz;
    float3 gravel=sample(i.gravel,p/2.,c).rgb;
    float3 sand=sample(i.sand,p/1.4,c).rgb;
    float scatter=.18*sin(p.y*1.6)+.10*sin(p.y*4.2+p.x*2.);
    float fade=smoothstep(3.88,4.88,abs(p.x)+scatter);
    Closure result=Closure();
    float track=abs(abs(p.x)-5.45-.18*sin(-p.y/19.));
    float rut=1.-smoothstep(.08,.18,abs(track-.72));
    float phase=p.x*34.+3.*sin(p.y*.55+p.x)+p.y*3.;
    float3 n=sample(i.normal,p/1.4,c).xyz*2.-1.;
    result.geometry_normal=normalize(c.NORMAL*max(.2,n.z)+float3(n.x*.65,0.,n.y*.65+.14*cos(phase)*(1.-rut)));
    float fleck=sample(i.gravel,p*float2(.84,.19)+.41,c).g;
    float deposit=saturate((fleck-.18)*2.9);
    sand*=lerp(float3(.59,.47,.35),float3(1.12,1.08,1.02),deposit);
    result.base_color=lerp(gravel,sand,fade)*(1.-.24*rut)*(.96+.04*cos(phase));
    result.specular_roughness=.94;
    return result;
}
