"""Pose hands in the torso frame, using the actual shoulder and elbow spans."""
import numpy as np
from scipy.spatial.transform import Rotation
from math import sin, cos


def align(a,b):
    a=a/np.linalg.norm(a)
    b=b/np.linalg.norm(b)
    return Rotation.from_quat(np.r_[np.cross(a,b),1+np.dot(a,b)])


def pose(bones,side,index,phase,moving,swing):
    s=1 if side=='l' else -1
    k=side.upper()+' '
    shoulder=bones[k+'UpperArm']
    upper=bones[k+'Forearm']-shoulder
    fore=bones[k+'Hand']-bones[k+'Forearm']
    a,b=map(np.linalg.norm,[upper,fore])
    wide=.305 if index%2 else .254
    roll=sin(phase+index*.78)
    if moving:
        target=[s*wide,shoulder[1]-.49,.014-.34*sin(swing)]
        if index%2:
            target=[s*.289,1.045,.155-.095*sin(swing)]
    else:
        target=[s*wide,shoulder[1]-.475,.055+.022*roll]
        # One patron addresses the child, who gestures toward the glass.
        if index==1:
            target=[s*.094,1.079+.014*roll,.218+.026*s]
        elif index==2 and s==1:
            point=(.5+.5*cos(phase))**3
            target=[.156,1.017+.43*point,.213+.29*point]
        elif index==3:
            target=[s*.115,1.152+.035*roll,.198+s*.022]
        elif index%5==0 and s==-1:
            target=[-.122,1.325+.097*roll,.237]
        elif index%3==0:
            target=[s*.123,1.036+.038*roll,.231]
        elif index%4==1 and s==1:
            target=[.293,1.069+.069*roll,.222]
    d=np.array(target)-shoulder
    length=np.clip(np.linalg.norm(d),abs(a-b)+.002,a+b-.002)
    axis=d/np.linalg.norm(d)
    pole=np.array([s*.65,-.74,-.95])
    bend=pole-axis*np.dot(pole,axis)
    bend/=np.linalg.norm(bend)
    h=(a*a-b*b+length*length)/(2*length)
    elbow=h*axis+np.sqrt(max(0,a*a-h*h))*bend
    r=align(upper,elbow)
    return r,align(fore,r.inv().apply(axis*length-elbow))
