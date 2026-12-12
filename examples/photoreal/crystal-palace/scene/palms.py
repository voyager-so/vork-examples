"""Bent stems with leaf scars and flared root collars."""
from math import sin,cos,pi
from random import Random
import numpy as np

def stems(p,G,buffers,mat):
    rng=Random(18)
    u=rng.uniform
    for i in range(9):
        a=u(.49,1.36)
        mat('bark'+str(i),[.119*a,.073*a,.037*a],specular_roughness=.76)
    with (p/'stems.bin').open('wb') as f:
        for i in range(15):
            name='trunk'+str(i)
            vertices=[]
            indices=[]
            N=17
            offset=u(-.34,.34)
            twist=u(-2,2)
            scars=rng.randint(42,83)
            for j in range(scars):
                variation=u(.973,1.048)
                for t,r in [(0,.98),(.12,1.077),(.29,1.029),(.89,.948)]:
                    h=(j+t)/scars
                    radius=(1+.69*np.exp(-17*h)-.16*h+.12*sin(h*7+twist))*variation*r
                    cx=offset*sin(h*pi)
                    cz=.095*sin(h*2*pi)
                    y=len(vertices)
                    for l in range(N):
                        a=l*2*pi/N
                        d=radius*(1+.054*cos(6*a+twist*h)+u(-.016,.016))
                        vertices.append([cx+d*cos(a),h+.0018*sin(a+j*.3),cz+d*sin(a)])
                        if y:
                            b=y+l
                            c=y+(l+1)%N
                            indices.extend([b-N,b,c,c,c-N,b-N])
            for suffix,data,typ in [('v',vertices,'vec3'),('i',indices,'u32')]:
                buffers[name+suffix]=dict(type=typ,file='stems.bin',offset=f.tell(),count=len(data))
                np.array(data,dtype='<u4' if typ=='u32' else '<f4').tofile(f)
            G[name]=dict(attributes=dict(POSITION=name+'v'),indices=name+'i')


def palm(obj,q,a,b,h,i):
    rng=Random(903+i)
    u=rng.uniform
    width=u(.078,.194)
    lean=u(-.116,.116)
    obj('bark'+str(i%9),(a,0,b),(width,h,width),'trunk'+str(i%15),q(lean))
    a-=sin(lean)*h
    h*=cos(lean)
    family=i%3
    count=rng.randint(14,32)
    scale=u(1.48,3.47)
    for j in range(count):
        theta=j*2.399+u(-.23,.23)
        age=j/count
        idx=min(15,int((1-age)*16))
        length=scale*u(.78,1.19)*(.65+.52*age)
        tint='leaf'+str(rng.randrange(2,9)) if age<.91 else 'bark'+str(rng.randrange(9))
        obj(tint,[a,h+.21-.35*age,b],[length,length*u(.75,1.31),length],'palm'+str(16*family+idx),q(theta,1))
