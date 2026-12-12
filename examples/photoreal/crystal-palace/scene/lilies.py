"""Large upturned Amazon lily pads on the pool and smaller floating rosettes."""
from math import pi,sin,cos,hypot
import numpy as np
from random import Random

def lily(p,G,buffers,obj,mat,q):
    rng=Random(341)
    u=rng.uniform
    mat('blush',[.77,.45,.39],specular_roughness=.49)
    mat('petal',[.87,.76,.68],specular_roughness=.54)
    mat('pollen',[.78,.43,.048])
    with (p/'lilies.bin').open('wb') as f:
        for i in range(6):
            v=[]
            idx=[]
            sections=[(.004,.004),(.23,.021),(.54,.028),(.88,.016),(.96,.024),(1,.061),(.996,.132),(.967,.15)]
            for j,(d,h) in enumerate(sections):
                for k in range(96):
                    a=k*pi/48
                    r=d*(1+.024*sin(5*a+i)+.017*cos(13*a))
                    rise=d*(.026*sin(3*a+i)+.008*cos(28*a))
                    v.append([r*cos(a),h+rise,r*sin(a)])
                    if j:
                        l=j*96+k
                        m=j*96+(k+1)%96
                        idx.extend([l-96,m-96,l,l,m-96,m])
            name='pad'+str(i)
            for suf,values,typ in [('p',v,'vec3'),('i',idx,'u32')]:
                buffers[name+suf]=dict(file='lilies.bin',type=typ,count=len(values),offset=f.tell())
                np.array(values,dtype='<u4' if typ=='u32' else '<f4').tofile(f)
            G[name]=dict(attributes=dict(POSITION=name+'p'),indices=name+'i')
    points=[]
    for i in range(420):
        a=u(-pi,pi)
        d=u(2.26,3.09)
        size=u(.285,.473) if i<25 else u(.061,.195)
        x,z=d*cos(a),d*sin(a)
        if size+d>3.22 or any(hypot(x-X,z-Z)<size+r+.014 for X,Z,r in points):
            continue
        points.append((x,z,size))
        obj('leaf'+str(rng.randrange(2,9)),[x,.333,-19+z],[size,size,size*u(.86,1)],'pad'+str(i%6),q(a,1))
        if i%8==1:
            x+=.72*size
            for k in range(17):
                angle=2.4*k
                r=.041 if k<9 else .022
                obj('petal' if k<9 else 'blush',[x+r*cos(angle),.386+.004*k,z-19+r*sin(angle)],[.084,.027,.034],'s',q(-angle,1))
            obj('pollen',[x,.454,z-19],[.035,.029,.035],'s')
