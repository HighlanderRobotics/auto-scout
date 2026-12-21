"""Damped cubic interpolation for short missing intervals on clear field segments."""
from itertools import groupby
from math import dist

from coverage_recovery import samples
from separate_tracks import weak
from terrain import clear,valid,inches,L,W


def anchor(p):
    return p and not p.get('bridged') and (not p.get('estimated') or
        p.get('method') in ('detector_track','fragment_box','corner_track','high_res'))


def curve(pts,a,b,weight=.6):
    n = b-a
    if not 2<=n<=10 or not all(anchor(pts.get(k)) for k in (a-1,a,b,b+1)):
        return {}
    left,right = inches(pts[a]),inches(pts[b])
    if not clear(left,right) or dist(left,right)>36*n:
        return {}
    def tangent(k,s):
        j = k+s*2 if anchor(pts.get(k+s*2)) else k+s
        return [(v-u)/(j-k) for u,v in zip(inches(pts[k]),inches(pts[j]))]
    v,w = tangent(a,-1),tangent(b,1)
    if max(dist(v,(0,0)),dist(w,(0,0)))>36:
        return {}
    result = {}
    prev = left
    for k in range(a+1,b):
        t = (k-a)/n
        p = tuple(x+(y-x)*t+weight*t*(1-t)*((1-t)*(n*r-(y-x))-t*(n*s-(y-x)))
                  for x,y,r,s in zip(left,right,v,w))
        if not valid(p) or dist(prev,p)>36 or not clear(prev,p):
            return {}
        prev = result[k] = p
    if dist(prev,right)>36 or not clear(prev,right):
        return {}
    return result


def isolated(grid,t,path,previous):
    """Avoid moving inferred positions when another robot is within one meter."""
    for k,p in path.items():
        if dist(p,previous[k])>20:
            return False
        for u,points in grid.items():
            if u!=t and k in points:
                q = inches(points[k])
                if min(dist(p,q),dist(previous[k],q))<=1/.0254:
                    return False
    return True


def refine(data):
    if data['fps']!=5:
        raise ValueError('Expected 5 Hz trajectories')
    grid = samples(data)
    changed = 0
    for t,pts in sorted(grid.items()):
        missing = sorted(k for k,p in pts.items() if weak(p) and 'linear_inches' not in p)
        for _,group in groupby(enumerate(missing),lambda pair:pair[1]-pair[0]):
            keys = [k for _,k in group]
            path = curve(pts,keys[0]-1,keys[-1]+1)
            if not path:
                continue
            if not isolated(grid,t,path,{k:inches(pts[k]) for k in path}):
                continue
            for k,(x,y) in path.items():
                old = inches(pts[k])
                if dist(old,(x,y))<.01:
                    continue
                pts[k].update(x=100*x/L,y=100*y/W,linear_inches=old)
                changed+=1
    return changed


if __name__=='__main__':
    from separate_tracks import run
    run(refine)
