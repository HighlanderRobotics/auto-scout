"""Calibrate far-side bumper stripes in a 1920x1080 split field broadcast.

This is a local linear fit for the far trench only. The close-up cameras have
their own origin, independent of the main camera homography.
"""
from collections import Counter
from math import dist
from pathlib import Path

import cv2
import numpy as np

from coverage_recovery import samples
from terrain import inches, L


def stripe(image, side):
    if side:
        image = cv2.flip(image, 1)
    region = image[204:338, 130:820]
    hue, sat, value = cv2.split(cv2.cvtColor(region, cv2.COLOR_BGR2HSV))
    color = ((hue < 15) | (hue > 165)) if side else ((hue > 95) & (hue < 138))
    mask = (color & (sat >= 76) & (value >= 55)).astype('float32')
    # Horizontal bumper with less alliance color immediately above and below.
    score = cv2.boxFilter(mask, -1, (65, 10))
    surround = cv2.boxFilter(mask, -1, (65, 7))
    score -= .5 * np.roll(surround, -11, axis=0) + .5 * np.roll(surround, 11, axis=0)
    result = []
    for _ in range(7):
        _, peak, _, (x, y) = cv2.minMaxLoc(score[40:114, 40:-40])
        if peak < .19:
            break
        x += 40
        y += 40
        result.append((x+130, y+204, round(peak, 3)))
        score[y-15:y+16, max(0, x-52):x+53] = 0
    return result


def capture(rows, k, image):
    if k%2 or not rows:
        return
    if image is None or image.shape[:2] != (1080,1920):
        rows.clear()
        return
    rows[k] = [stripe(image[720:, 960*i:960*(i+1)], i) for i in range(2)]


def extract(folder, count, rows=None):
    """Fill only missing samples if the main detector already decoded images."""
    if rows is None:
        rows = [None] * count
    for k in range(0, count, 2):
        if not rows or rows[k] is not None:
            continue
        image = cv2.imread(str(Path(folder)/f'f_{k:04d}.jpg'))
        capture(rows,k,image)
        if k % 200 == 0:
            print('Lane camera', k, '/', count, flush=True)
    return rows


def references(data, side):
    """Only initial tracker points, excluding mediated and reassigned positions."""
    raw = samples(data)
    result = {}
    for team in data['roster'][3*side:3*side+3]:
        for k, p in raw.get(team, {}).items():
            if p.get('estimated') or p.get('bridged') or str(p.get('source_id')).endswith(':None'):
                continue
            x, y = inches(p)
            x = L-x if side else x
            if 10 < x < 195 and y < 100:
                result.setdefault(k, []).append((x,y))
    return result


def register(ref, rows, side, omit=None):
    """Robust intercept vote. Manual offsets are never imported between matches."""
    frequency = Counter()
    proposals = []
    observed = 0
    for k, frame in enumerate(rows):
        if frame is None or (omit is not None and (k//40)%3 == omit):
            continue
        observed += 1
        for u, v, s in frame[side]:
            if s <= .30 or not 249 < v < 300:
                continue
            frequency[u//35,v//10] += 1
            for x,y in ref.get(k, ()):
                if abs(u-(150+2.5*x)) < 230:
                    proposals.append((k,x,y,u,v,s))
    if len(proposals)<10:
        return None
    k,x,y,u,v,s = np.asarray(proposals).T
    # Prior magnification in pixels per inch for the fixed broadcast layout.
    du, dv = u-2.55*x, v-.31*y
    weights = np.array([max(0,1-frequency[a//35,b//10]/(.16*observed))
                        for a,b in zip(u,v)])*s
    hist = np.histogram2d(du,dv,bins=[np.arange(-50,510,15),np.arange(210,330,4)],weights=weights)[0]
    density = cv2.GaussianBlur(hist,(7,7),1.2)
    a,b = np.unravel_index(density.argmax(),density.shape)
    keep = (abs(du-(15*a-43))<50)&(abs(dv-(4*b+212))<10)&(weights>.1)
    if len(set(k[keep]))<10 or np.ptp(x[keep])<42:
        return None
    return float(np.median(du[keep])),float(np.median(dv[keep]))


def project(offset, hit):
    return (hit[0]-offset[0])/2.55, (hit[1]-offset[1])/.31


def agreement(ref, rows, side, offset, fold=None):
    errors = []
    for k,points in ref.items():
        if rows[k] is None or len(points)!=1:
            continue
        if fold is not None and (k//40)%3!=fold:
            continue
        choices = [project(offset,hit) for hit in rows[k][side] if hit[2]>=.3]
        # Never match to the closest reference during evaluation.
        choices = [(x,y) for x,y in choices if 10<x<195 and 0<y<100]
        if len(choices)==1:
            errors.append(dist(choices[0],points[0]))
    return errors


def validate(ref, rows, side):
    errors = []
    for fold in range(3):
        offset = register(ref,rows,side,fold)
        if offset is not None:
            errors.extend(agreement(ref,rows,side,offset,fold))
    return errors


def prune(rows, side):
    """Remove static field graphics and one-frame flashes."""
    freq = np.zeros((360,960),np.float32)
    for frame in rows:
        if frame is not None:
            for x,y,w in frame[side]:
                if w>=.24:
                    freq[y-7:y+8,x-36:x+37]+=1
    n = sum(frame is not None for frame in rows)
    out = []
    for k,frame in enumerate(rows):
        if frame is None:
            out.append(None)
            continue
        selected = [[],[]]
        for x,y,w in frame[side]:
            if w<.25 or freq[y,x]>n*.32:
                continue
            if any(any(abs(x-a)<45 and abs(y-b)<9 for a,b,_ in rows[j][side])
                   for j in (k-2,k+2) if 0<=j<len(rows) and rows[j]):
                selected[side].append((x,y,w))
        out.append(selected)
    return out


def calibrated(data, rows, side, history=None):
    refs = references(data,side)
    usable = prune(rows,side)
    offset = register(refs,usable,side)
    errors = validate(refs,usable,side)
    near = sum(e<39.37 for e in errors)
    median = float(np.median(errors)) if errors else None
    ok = offset is not None and len(errors)>=12 and near>=.7*len(errors) and median<=25
    report = dict(accepted=ok, tested=len(errors), within_1m=near, median_in=median,
                  offset=offset)
    if history:
        from lane_history import update
        image,root,match = history
        prior = update(image,side,root,match,report)
        if prior is not None:
            offset = prior
            ok = True
            local = agreement(refs,usable,side,offset)
            report.update(accepted=True,transferred=True,offset=offset,
                          transfer_tested=len(local),transfer_near=sum(e<=39.37 for e in local))
    result = {}
    if ok:
        for k,frame in enumerate(usable):
            if frame is None:
                continue
            for hit in frame[side]:
                x,y = project(offset,hit)
                if 85<=x<=195 and 0<=y<=105 and hit[2]>=.3:
                    result.setdefault(k,[]).append(((x,max(y,15)),hit))
    return result, report


def candidate(gap, hits, endpoints):
    """A repeating band must localize one cluster, then leave its location."""
    if not endpoints or any(not (75<x<220 and 0<y<=110) for x,y in endpoints):
        return {}
    options = [(k,p,h) for k in gap for p,h in hits.get(k,())]
    if not options:
        return {}
    ranked = []
    for center in sorted(set(p for _,p,_ in options)):
        # Group a stopped robot's samples. Each frame has one vote.
        group = {}
        for k,p,h in options:
            if dist(center,p)<=24 and (k not in group or group[k][1][2]<h[2]):
                group[k]=(p,h)
        if len(group)<max(5,len(gap)*.27):
            continue
        target = tuple(np.median([v[0] for v in group.values()],axis=0))
        if any(dist(target,p)>90 for p in endpoints):
            continue
        weight = sum(h[2] for p,h in group.values())
        if weight/len(group)<.36:
            continue
        ranked.append((weight,target,group))
    if not ranked:
        return {}
    weight,target,group = max(ranked,key=lambda item:item[0])
    if any(score>=weight*.65 and dist(other,target)>32 for score,other,_ in ranked):
        return {}
    after = range(gap[-1]+8,gap[-1]+45)
    if sum(any(dist(p,target)<24 for p,h in hits.get(k,())) for k in after)>8:
        return {}
    return group


def refine(group, gap, rows, side, offset):
    """Recover stripes that grazed a frequent background location.

    Require the original cluster and a nearby confirmed sample in time.
    """
    if not group:
        return {}
    center = tuple(np.median([p for p,h in group.values()],axis=0))
    result = dict(group)
    for k in gap:
        if k in group or not rows[k] or min(abs(k-i) for i in group)>10:
            continue
        for hit in rows[k][side]:
            p = project(offset,hit)
            if hit[2]>=.35 and dist(p,center)<23 and p[1]>=15:
                result[k]=(p,hit)
                break
    return result


def bridge(gap, group, anchors, occupied):
    """Join the band to the tracker, skipping implausible jumps and collisions."""
    from terrain import valid, clear, SPEED
    if not group:
        return {}
    # A frame's stripe location can jitter horizontally from which portion of
    # the number is visible. Smooth only within the measured cluster.
    centers = {}
    for k in group:
        window = [p for i,(p,h) in group.items() if abs(i-k)<=5]
        centers[k] = tuple(map(float,np.median(window,axis=0)))
    start,stop = gap[0]-1, gap[-1]+1
    centers.update(anchors)
    if max(group)<stop-6 or (start>=0 and min(group)>start+6):
        return {}
    if start<0 and min(group)>5:
        return {}
    # Move smoothly onto the supported track near an exit from behind the hub.
    for end,step in ((start,1),(stop,-1)):
        if end not in anchors:
            continue
        for j in range(1,5):
            k = end+step*j
            if k in centers:
                ratio = j/5
                centers[k] = tuple(x+(y-x)*ratio for x,y in zip(anchors[end],centers[k]))
    proposed = {}
    ordered = sorted(centers)
    for a,b in zip(ordered,ordered[1:]):
        left,right = centers[a],centers[b]
        if b-a>6:
            continue
        if dist(left,right)>(b-a)*SPEED/5 or not clear(left,right):
            return {}
        for k in range(max(a,gap[0]),min(b,gap[-1])+1):
            p = tuple(x+(y-x)*(k-a)/(b-a) for x,y in zip(left,right))
            if not valid(p) or any(dist(p,q)<23 for q in occupied.get(k,())):
                return {}
            proposed[k] = p
    return proposed


def recover(data, rows, history=None):
    from itertools import groupby
    from terrain import W
    if data['fps']!=5 or len(rows)!=len(data['frames']) or len(rows)<300:
        return []
    if data['summary'].get('lane_cameras'):
        return data['summary']['lane_cameras']
    raw = samples(data)
    reports = []
    pending = []
    for side in (0,1):
        hits,report = calibrated(data,rows,side,history) if history else calibrated(data,rows,side)
        reports.append(report)
        report['segments'] = []
        if not hits:
            continue
        def local(p):
            x,y = inches(p)
            return (L-x if side else x, y)
        for team in data['roster'][3*side:3*side+3]:
            pts = raw.get(team,{})
            if len(pts)<100:
                continue
            for missing,indices in groupby(range(len(rows)),lambda k:k not in pts):
                gap = list(indices)
                if not missing or len(gap)<10 or gap[-1]+45>=len(rows):
                    continue
                anchors = {k:local(pts[k]) for k in (gap[0]-1,gap[-1]+1) if k in pts}
                group = candidate(gap,hits,list(anchors.values()))
                if not group:
                    continue
                group = refine(group,gap,rows,side,report['offset'])
                occupied = {k:[local(p[k]) for other,p in raw.items() if other!=team and k in p]
                            for k in gap}
                proposed = bridge(gap,group,anchors,occupied)
                if proposed:
                    pending.append((side,team,proposed,group))

    tracks = {t['team']:t for t in data['tracks']}
    for side,team,proposed,group in pending:
        if any(side==s and team!=other and (
                any(group[k][1]==bands[k][1] for k in group.keys()&bands.keys())
                or any(dist(proposed[k],path[k])<23 for k in proposed.keys()&path.keys()))
                for s,other,path,bands in pending):
            continue
        points = tracks[team]['points']
        for k,(x,y) in proposed.items():
            p = dict(t=data['frames'][k]['t'],x=(L-x if side else x)*100/L,y=y*100/W,
                     estimated=True,method='lane_camera' if k in group else 'lane_motion')
            if k in group:
                p['stripe_uv_score'] = list(group[k][1])
            points.append(p)
        points.sort(key=lambda p:p['t'])
        reports[side]['segments'].append(dict(team=team,first=min(proposed),last=max(proposed),
            samples=len(proposed),supported=len(group.keys()&proposed.keys())))
    data['summary']['lane_cameras'] = reports
    return reports
