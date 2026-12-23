"""Experimental lower camera registration with time-blocked validation."""
from math import dist
import numpy as np
import cv2

from coverage_recovery import samples, feasible
from terrain import inches, L


def candidates(rows, camera):
    """Reject detections on borders, the scoreboard banner or crowd."""
    for k,boxes in rows.items():
        for a,b,c,d,s,col,share in boxes:
            if (a>960)!=camera or c-a<55 or d>355 or b<130 or s<.48 or not col or share<.8:
                continue
            if (a<960 and c>=940) or (camera and a<980) or a<15 or c>1905:
                continue
            x=(a+c)/2
            if d>=290 and 610<x<1310:
                continue
            yield int(k),[x if not camera else 1920-x,d],col,s,[a,b+720,c,d+720]


def correspondences(data,source,camera):
    positions=samples(data)
    for k,uv,col,_,_ in source:
        for team in data['roster'][:3] if col=='blue' else data['roster'][3:]:
            p=positions.get(team,{}).get(k)
            if not p or p.get('estimated') or p.get('bridged'):
                continue
            x,y=inches(p)
            if camera:
                x=L-x
            if x<225 and abs((uv[0]-100)/3.4-x)<110:
                yield (k,*uv,x,y)


def fit(pairs):
    if len(pairs)<30:
        return None
    uv=pairs[:,1:3]
    xy=pairs[:,3:]
    mat,inliers=cv2.findHomography(uv,xy,cv2.RANSAC,18,maxIters=6000)
    if mat is None or inliers.sum()<22:
        return None
    keep=inliers.ravel().astype(bool)
    if min(np.ptp(xy[keep],axis=0))<60 or len(set(pairs[keep,0]))<20:
        return None
    # A plausible camera sees a deeper point higher in the image.
    for u,v in [(280,305),(460,315),(525,335)]:
        a,b,c=cv2.perspectiveTransform(np.float64([[[u,v],[u+10,v],[u,v+10]]]),mat)[0]
        if not (0.5<b[0]-a[0]<10 and 3<c[1]-a[1]<80):
            return None
    return mat


def project(uv,mat):
    u,v=uv
    p,q=cv2.perspectiveTransform(np.float64([[[u,v],[u,v+4]]]),mat)[0]
    if not (4<p[0]<210 and 0<p[1]<250 and dist(p,q)<23):
        return None
    return tuple(map(float,p))


def register(data,rows,camera):
    """Require independent evidence over three disjoint groups of 8-second blocks."""
    source=list(candidates(rows,camera))
    pairs=np.array(list(correspondences(data,source,camera)))
    mat=fit(pairs)
    if mat is None:
        return None,dict(pairs=len(pairs),accepted=False)
    frame_points=samples(data)
    errors=[]
    for fold in range(3):
        local=fit(pairs[(pairs[:,0]//40)%3!=fold])
        if local is None:
            continue
        for k,uv,col,_,_ in source:
            if (k//40)%3!=fold:
                continue
            pos=project(uv,local)
            if pos is None:
                continue
            pts=[]
            for team in data['roster'][:3] if col=='blue' else data['roster'][3:]:
                p=frame_points.get(team,{}).get(k)
                if p and not p.get('estimated'):
                    x,y=inches(p)
                    pts.append((x if not camera else L-x,y))
            if len(pts)==3:
                errors.append(min(dist(pos,z) for z in pts))
    ok=len(errors)>=15 and np.mean(np.array(errors)<39.37)>=.90 and np.median(errors)<14
    return mat if ok else None,dict(pairs=len(pairs),accepted=bool(ok),tested=len(errors),
        near=sum(e<=39.37 for e in errors),median=round(float(np.median(errors)),1) if errors else None)


def supplement(data,boxes,rows):
    stats=[]
    known=samples(data)
    for camera in (0,1):
        mat,score=register(data,rows,camera)
        score['added']=0
        stats.append(score)
        if mat is None:
            continue
        pending={}
        for k,uv,col,s,box in candidates(rows,camera):
            p=project(uv,mat)
            if p is None:
                continue
            pos=(L-p[0] if camera else p[0],p[1])
            if dist(feasible(pos),pos)>15:
                continue
            pending.setdefault(k,[]).append((pos,col,s,box))
        for k,options in pending.items():
            for pos,col,s,box in options:
                if any(dist(pos,z['pos'])<40 for z in boxes[k]):
                    continue
                if any(k in pts and dist(pos,inches(pts[k]))<40 for pts in known.values()):
                    continue
                if not any(c==col and dist(pos,q)<32 for t in (k-2,k+2)
                           for q,c,_,_ in pending.get(t,[])):
                    continue
                boxes[k].append(dict(box=box,side=col,pos=pos,score=s,confirmed=True,
                                     origin='lower_right' if camera else 'lower_left',read=None))
                score['added']+=1
    return stats
