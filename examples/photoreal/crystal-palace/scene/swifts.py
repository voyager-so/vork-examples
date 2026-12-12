"""Small flock chasing insects under the nave glass."""
from math import sin,cos,pi,atan2

def flock(nodes,tracks,q):
    for i in range(7):
        name=f'swift{i}'
        def mesh(x,y,z,w,h,d,angle=0):
            return dict(type='mesh',geometry='s',materials=['coal'],translation=[x,y,z],
                        scale=[w,h,d],rotation=q(angle,1))
        kids=[mesh(0,0,0,.047,.042,.174)]
        for side in (-1,1):
            kids.append(mesh(.014*side,0,.095,.015,.011,.092,.25*side))
            wing=[mesh(.059*side,0,0,.137,.017,.062),
                  mesh(.157*side,0,.026,.136,.011,.036,-.48*side)]
            period=.146+.003*i
            keys=[[period*j/8,q(side*(.12+.67*sin(j*pi/4)),2)] for j in range(9)]
            kids.append(dict(type='node',name=name+str(side),children=wing,animation=[dict(loop=True,offset=i*.039,
                        tracks=[dict(path=['rotation'],keys=keys)])]))
        nodes.append(dict(name=name,type='node',children=kids))
        def pos(t):
            u=t-i*.21
            return [6.2*sin(.79*u+.17*i),10+.78*i+2.1*sin(.94*u+i),-15-6.4*u-.86*i]
        def yaw(t):
            return q(-atan2(6.2*.79*cos(.79*(t-i*.21)+.17*i),6.4),1)
        for field,fn in [('translation',pos),('rotation',yaw)]:
            tracks.append(dict(path=['nodes',name,field],keys=[[j/12,fn(j/12)] for j in range(241)]))
