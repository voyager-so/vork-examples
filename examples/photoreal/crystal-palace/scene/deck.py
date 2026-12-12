"""Board ends land on a joist. Drainage slots reveal the bearers below."""
import numpy as np
from collections import defaultdict
from random import Random


def deck(p,G,buffers,obj,mat):
    rng=Random(835)
    u=rng.uniform
    groups=defaultdict(list)
    pitch=.6096
    mat('nail',[.067,.049,.037],base_metalness=.63,specular_roughness=.57)
    for i in range(-85,86):
        # Joint staggering uses clear lengths of twelve to twenty-four feet.
        j=-rng.randrange(12)
        while j<194:
            length=rng.randrange(6,13)
            a=16-j*pitch-u(.001,.005)
            j+=length
            b=16-j*pitch+u(.001,.005)
            x=.18*i+u(-.001,.001)
            w=.08365+u(-.0013,.0013)
            top=u(-.0014,.0003)
            roll=u(-.001,.001)
            key='oak'+str(rng.randrange(27))
            if (x*x+((a+b)/2+19)**2)<18:
                key='wet'+str(rng.randrange(6))
            # Section goes from the left edge across the crown and down the right.
            profile=[(-w,-.0381),(-w,top-.003),(-w+.003,top-roll),(w-.003,top+roll),(w,top-.003),(w,-.0381)]
            flip=rng.randrange(2)
            for n,(s,t) in enumerate(zip(profile,profile[1:])):
                v0,v1=[0,.018,.043,.958,.982,1][n:n+2]
                for z,(dx,h),v in [(a,s,v0),(a,t,v1),(b,t,v1),(b,s,v0)]:
                    groups[key].append((x+dx,h,z,v,abs(flip-int(z==a))))
            if abs(i)>41 or a<-31 or b>6:
                continue
            for z in np.arange(a-pitch,b,-pitch):
                for side in (-1,1):
                    x0=x+side*u(.047,.058)
                    h=top+side*roll*.65+.00045
                    d=u(.0033,.0058)
                    z0=z+u(-.011,.011)
                    for dx,dz in [(-d,0),(0,d),(d,0),(0,-d)]:
                        groups['nail'].append((x0+dx,h,z0+dz,0,0))
    with (p/'boards.bin').open('wb') as f:
        for m,rows in groups.items():
            name='boards'+m
            data=np.array(rows,dtype='<f4')
            ix=(np.arange(len(rows)//4)[:,None]*4+[0,1,2,0,2,3]).astype('<u4').ravel()
            for suffix,typ,values in [('p','vec3',data[:,:3]),('t','vec2',data[:,3:]),('i','u32',ix)]:
                buffers[name+suffix]=dict(type=typ,file='boards.bin',offset=f.tell(),count=len(values))
                values.tofile(f)
            G[name]=dict(attributes=dict(POSITION=name+'p',TEXCOORD_0=name+'t'),indices=name+'i')
            obj(m,[0,0,0],[1,1,1],name)
