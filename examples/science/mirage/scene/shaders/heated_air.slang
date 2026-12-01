import vork;

struct Inputs {};
PropagationStep propagation(PropagationContext c, Inputs i) {
    float3 p=c.position;
    float crest=(-p.z-545.)/65.;
    float rise=.78*exp(-crest*crest);
    float y=max(p.y-.38*sin(-p.z/115.)-rise,0.);
    float phase=.85*p.x+.046*p.z-.8*c.time;
    float skin=25.*exp(-y/.005);
    // Wind advects narrow cells along the road. Their vertical extent varies
    // independently of the surface temperature.
    float bend=.18*p.z+.6*c.time;
    float cellA=5.2*p.x+.032*p.z-.73*c.time+1.4*sin(bend);
    float twist=1.6*p.x-.053*p.z+.38*c.time;
    float cellB=9.7*p.x-.079*p.z+1.12*c.time+1.3*sin(twist);
    // Long down-road cells keep transverse temperature differences coherent
    // along the grazing ray. Smaller advected cells wrinkle each boundary.
    float ribbon=2.8*p.x+.007*p.z+.68*sin(1.1*p.x-.016*p.z)-.32*c.time;
    float3 dr=float3(2.8,0.,.007)+.68*cos(1.1*p.x-.016*p.z)*float3(1.1,0.,-.016);
    float height=.10+.028*sin(ribbon)+.035*sin(cellA)+.023*sin(cellB);
    float3 dh=.028*cos(ribbon)*dr+.035*cos(cellA)*float3(5.2,0.,.032+.252*cos(bend))
             +.023*cos(cellB)*(float3(9.7,0.,-.079)+1.3*cos(twist)*float3(1.6,0.,-.053));
    float plume=7.*exp(-y/height);
    float wave=3.7*p.x+.23*p.z+1.3*c.time;
    float lane=exp(-.12*p.x*p.x);
    float edge=.60+.40*lane;
    float fluct=1.+.22*sin(phase)+.24*sin(wave);
    // Beyond the visible crest the asphalt gives way to cooler distant ground.
    float fetch=saturate((-p.z-275.)/105.);
    float fade=1.-fetch*fetch*(3.-2.*fetch);
    float modulation=edge*fluct*fade;
    float hot=(skin+plume)*modulation;
    float T=305.+hot;
    float n=1.000263+1.8*.000263*(305./T-1.);
    float dlog=-1.8*.000263*305./(T*T*n);
    float3 slope=float3(.85,0.,.046)*(.22*cos(phase))
                +float3(3.7,0.,.23)*(.24*cos(wave));
    float3 horizontal=(skin+plume)*(edge*slope+float3(-.096*p.x*lane*fluct,0.,0.));
    horizontal*=fade;
    horizontal.z+=(skin+plume)*edge*fluct*6.*fetch*(1.-fetch)/105.;
    horizontal+=modulation*plume*y/(height*height)*dh;
    float vertical=-modulation*(skin/.005+plume/height);
    float3 g=dlog*float3(horizontal.x,vertical,horizontal.z+vertical*(.38/115.*cos(p.z/115.)-2.*crest*rise/65.));
    float3 d=c.direction;
    PropagationStep s;
    s.distance=clamp((.0008+.10*y)/(abs(d.y)+.004),.035,4.);
    s.direction=normalize(d+.5*(c.previous_distance+s.distance)*(g-d*dot(d,g)));
    return s;
}
