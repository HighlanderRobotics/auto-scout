"""Only admit a second view after withheld field registration and deduplication."""
from collections import defaultdict
from math import dist

import numpy as np
import cv2

from coverage_recovery import direct, feasible, samples
from lower_views import project, correspondences
from parallax_audit import pair_indices
from terrain import L, inches


def camera_rows(cache, camera):
    for k, frame in sorted(cache.items()):
        boxes = frame[camera]
        for i,j in pair_indices(boxes).items():
            a,b,c,d,s,_ = boxes[i]
            x,y,u,v,confidence,cls = boxes[j]
            if min(s,confidence)<.30 or c-a<45 or a<6 or c>954 or b<110:
                continue
            center = (x+u)/2
            bottom = v
            if d>358 or bottom>358 or bottom<205:
                continue
            uv = (960-center if camera else center,bottom)
            if not 90<uv[0]<820 or (uv[0]>620 and bottom>292):
                continue
            side = 'blue' if cls==3 else 'red'
            yield k,uv,side,s,[960*camera+a,720+b,960*camera+c,720+d]


def fit(pairs):
    """Balance static views and reject fits collapsing distinct robots together."""
    if len(pairs)<30:
        return None
    cells = defaultdict(list)
    for row in pairs:
        cells[tuple(np.floor(row[1:] / [45,10,18,18]).astype(int))].append(row)
    balanced = np.array([r for rows in cells.values()
                         for r in rows[::max(1,len(rows)//3)][:3]])
    if len(balanced)<15:
        return None
    uv,xy = balanced[:,1:3].copy(),balanced[:,3:].copy()
    choices = []
    forward,_ = cv2.findHomography(uv,xy,cv2.RANSAC,15,maxIters=3000)
    reverse,_ = cv2.findHomography(xy,uv,cv2.RANSAC,21,maxIters=3000)
    affine,_ = cv2.estimateAffine2D(uv,xy,ransacReprojThreshold=16,maxIters=3000)
    candidates = [forward]
    if reverse is not None and abs(np.linalg.det(reverse))>1e-8:
        candidates.append(np.linalg.inv(reverse))
    if affine is not None:
        candidates.append(np.vstack([affine,[0.,0.,1.]]))
    for mat in candidates:
        if mat is None or not np.isfinite(mat).all():
            continue
        if not plausible(mat):
            continue
        pred = cv2.perspectiveTransform(uv[None,:,:].copy(),mat)[0]
        err = np.linalg.norm(pred-xy,axis=1)
        keep = err<18
        if keep.sum()<14 or min(np.ptp(xy[keep],axis=0))<55:
            continue
        if len(set(balanced[keep,0]))<12:
            continue
        choices.append((np.maximum(18-err,0).sum(),mat))
    return max(choices,key=lambda item:item[0])[1] if choices else None


def plausible(mat):
    for u,v in [(280,305),(460,315),(525,335)]:
        a,b,c = cv2.perspectiveTransform(np.float64([[[u,v],[u+10,v],[u,v+10]]]),mat)[0]
        if not (1<b[0]-a[0]<8 and 5<c[1]-a[1]<55 and abs(b[1]-a[1])<6):
            return False
    return True


def validate(data, source, camera):
    pairs = np.array(list(correspondences(data,source,camera)))
    report = dict(pairs=len(pairs),accepted=False,tested=0,near=0,added=0)
    mat = fit(pairs)
    if mat is None:
        return None,report
    grid = samples(data)
    errors = []
    blocks = set()
    for fold in range(3):
        held = fit(pairs[(pairs[:,0]//40)%3!=fold])
        if held is None:
            continue
        for k,uv,side,_,_ in source:
            if (k//40)%3!=fold:
                continue
            point = project(uv,held)
            if point is None:
                continue
            pos = (L-point[0] if camera else point[0],point[1])
            teams = data['roster'][:3] if side=='blue' else data['roster'][3:]
            supported = [inches(grid[t][k]) for t in teams if k in grid[t]
                         and not grid[t][k].get('estimated') and not grid[t][k].get('bridged')]
            # An unobserved teammate must not be used to explain a bad projection.
            if len(supported)!=3:
                continue
            errors.append(min(dist(pos,p) for p in supported))
            blocks.add(k//40)
    report.update(tested=len(errors),near=sum(err<=39.37 for err in errors),blocks=len(blocks),
                  median=round(float(np.median(errors)),2) if errors else None)
    if (len(errors)<15 or len(blocks)<3 or report['near']<.9*len(errors)
            or report['median']>=14):
        return None,report
    report['accepted'] = True
    return mat,report


def supplement(data, boxes, cache):
    reports = []
    original = [direct(boxes,k) for k in range(len(boxes))]
    for camera in (0,1):
        source = list(camera_rows(cache,camera))
        mat,report = validate(data,source,camera)
        reports.append(report)
        if mat is None:
            continue
        pending = defaultdict(list)
        for k,uv,side,s,box in source:
            point = project(uv,mat)
            if point is None:
                continue
            pos = (L-point[0] if camera else point[0],point[1])
            if dist(feasible(pos),pos)>15:
                continue
            pending[k].append(dict(box=box,pos=pos,side=side,score=s,confirmed=True,
                                   read=None,supplement=True,origin='corner'+str(camera)))
        for k,items in pending.items():
            for r in sorted(items,key=lambda r:-r['score']):
                if len(original[k])>=6 or sum(z['side']==r['side'] for z in original[k])>=3:
                    continue
                if any(dist(z['pos'],r['pos'])<40 for z in original[k]):
                    continue
                if not any(z['side']==r['side'] and dist(r['pos'],z['pos'])<33
                           for t in (k-1,k+1) for z in pending.get(t,[])):
                    continue
                boxes[k].append(r)
                original[k].append(r)
                report['added']+=1
    return reports
