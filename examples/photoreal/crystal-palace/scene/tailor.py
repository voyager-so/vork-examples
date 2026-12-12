"""Woven patterns, applied braid, gathered capes and bonnets."""
from math import pi, sin,cos
import numpy as np
from PIL import Image


def clothes(p,G,buffers,M,images,cast):
    rng=np.random.default_rng(18541)
    with (p/'costume.bin').open('wb') as f:
        for i,person in enumerate(cast):
            if i%2==0:
                continue
            colour=person[5]
            key='dress'+str(i)
            y,x=np.mgrid[0:512,0:1024]
            # The wallpaper repeat is continuous across the back seam.
            vertical=np.minimum(x%64,64-x%64)
            horizontal=np.minimum(y%48,48-y%48)
            field=np.ones_like(x,dtype=float)
            style=(i//2)%5
            if style==0:
                field-=(vertical<9)*.26+(horizontal<7)*.21
                field+=(vertical==17)*.45+(horizontal==13)*.31
            elif style==1:
                field+=.48*(vertical<2)-.29*(vertical<7)
            elif style==2:
                field+=.45*(((x+y//32*16)%32-16)**2+((y%32)-16)**2<12)
            elif style==3:
                field-=.23*(horizontal<4)
            field+=rng.normal(0,.037,x.shape)
            field*=1-.13*(np.cos(x*pi/2)**10)
            tint=np.asarray(M[colour]['inputs']['base_color'])**.45
            rgb=field[:,:,None]*tint
            for j in range(1+style%3):
                row=468-j*(14+style*4)
                rgb[row:row+4]=tint*.47
                rgb[row-3:row-1]=[.69,.57,.41]
            rgb[-12:]*=.48
            Image.fromarray(np.clip(rgb*255,0,255).astype('uint8')).save(p/(key+'.jpg'),quality=95)
            images[key]=dict(file=key+'.jpg')
            M[key]=dict(inputs=dict(base_color=dict(image=key),specular_roughness=.83))
            for kind in ('dress','shawl','hood'):
                pos=[]
                uv=[]
                idx=[]
                rows=51
                n=148
                folds=15+i%11
                width=rng.uniform(.37,.54)
                if i==3:
                    width=.382
                height=rng.uniform(.032,.093)
                level=rng.uniform(.25,.49)
                for j in range(rows):
                    t=j/(rows-1)
                    for l in range(n+1):
                        a=2*pi*l/n
                        sweep=.032*sin(5*a+i)+.017*cos(11*a-i)
                        if kind=='dress':
                            y=1.05-(1.05-height)*t
                            r=.147+(width-.147)*(1-(1-t)**(1.12+.19*style))
                            seams=(t+sweep*.41)*[3,4,2,6,5][style]
                            if style in (0,2,3):
                                r+=.031*t**.6*(seams%1)**2
                            r+=.021*sin(folds*a+.36*sin(6*a+t*3)+i*t*.31)*(.52+.48*t)
                            r+=.013*sin(7*a-t*4+i)+.008*sin(13*a+6*t)
                            pt=[r*cos(a),y+sweep*t*t*.53,r*sin(a)*.88-.085*t]
                        elif kind=='shawl':
                            drop=(.44+.56*abs(sin(a))**2)*level
                            y=1.493-t*drop
                            x=.084+.191*np.sin(t*pi*.61)**.7
                            z=.095+.103*np.sin(t*pi*.61)
                            pt=[x*cos(a)+sweep*t*.25,y+sweep*t*.39,z*sin(a)-.014]
                        else:
                            # Bonnet following the crown, opening to the face.
                            arc=pi*(.14+.72*l/n)
                            radius=.051+.104*t**.53+.014*sin(arc*21)*t**4
                            pt=[radius*cos(arc),.042+radius*sin(arc)-.031*t,-.144+.254*t]
                        pos.append(pt)
                        uv.append((l/n,t))
                        if j and l:
                            b=len(pos)-1
                            idx.extend([b-n-2,b-n-1,b,b,b-1,b-n-2])
                name=kind+str(i)
                a=np.asarray(pos)
                ix=np.asarray(idx).reshape(-1,3)
                x,y,z=a[ix].transpose(1,0,2)
                normals=np.zeros_like(a)
                for l in range(3):
                    np.add.at(normals,ix[:,l],np.cross(y-x,z-x))
                normals/=np.maximum(1e-8,np.linalg.norm(normals,axis=1,keepdims=True))
                for suf,values,typ in [('p',pos,'vec3'),('t',uv,'vec2'),('n',normals,'vec3'),('i',idx,'u32')]:
                    buffers[name+suf]=dict(type=typ,file='costume.bin',offset=f.tell(),count=len(values))
                    np.array(values,dtype='<u4' if typ=='u32' else '<f4').tofile(f)
                G[name]=dict(attributes=dict(POSITION=name+'p',NORMAL=name+'n',TEXCOORD_0=name+'t'),indices=name+'i')
