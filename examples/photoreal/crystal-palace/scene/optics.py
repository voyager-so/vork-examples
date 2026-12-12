"""A descending push, a bank around Osler and a climbing reveal."""
from math import cos,sin,pi
from scipy.interpolate import CubicSpline

# time, position, yaw/pitch in degrees, focus in metres
marks=[
 (0,4.4,10.6,12,-8,-12,28),
 (2,3.3,8,6,-9,-8,24),
 (5,-.9,3.35,-5,2,6,14),
 (7,-4.3,5.35,-11,19,-3,10),
 (9,-5.15,10.7,-17,23,-22,10),
 (11,-2.7,14,-24,12,-19,20),
 (15,3.6,15.7,-42,-7,-14,30),
 (18,2.4,12.2,-54,-6,-8,28),
 (20,.5,11.2,-58,0,-4,30)]
flight=CubicSpline([r[0] for r in marks],[r[1:] for r in marks],bc_type='natural')

def photograph(nodes,tracks,materials):
    camera=next(n for n in nodes if n.get("name")=="cam")
    materials["optic"]=camera["material"]
    camera["material"]="optic"
    def travel(s):
        x,y,z=flight(s)[:3]
        return [x+.018*cos(s*1.58),y+.011*sin(s*2.17),z+.023*sin(s*1.21)]
    def aim(s):
        x,y,z=travel(s)
        a,b=flight(s)[3:5]*pi/180
        return [x+20*sin(a)*cos(b),y+20*sin(b),z-20*cos(a)*cos(b)]
    for path,fn in [
        (['translation'],travel),(['target'],aim),
        (['material','inputs','focus_distance'],lambda s:flight(s)[5]),
        (['material','inputs','lens'],lambda s:20.4+3/flight(s)[5])]:
        tracks.append(dict(path=(['materials','optic']+path[1:] if path[0]=='material' else ['nodes','cam']+path),keys=[[j/12,fn(j/12)] for j in range(241)]))
