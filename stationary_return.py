"""Verify prolonged stops by matching foreground structure through an occlusion."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from math import dist
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from benchmark_crabbots import MATCHES
from compare_runs import compare_local
from coverage_recovery import samples,guard_for
from evaluate_selective import snapshot
from terrain import inches,valid,clear,L,W
from window_detector import image,load_all


def seeds(pts,rows,side,first,last):
    """Require a stable run and multiple main-view boxes before the gap."""
    for end in range(first-1,max(9,first-61),-1):
        span = range(end-11,end+1)
        if not all(k in pts for k in span):
            continue
        center = tuple(np.median([inches(pts[k]) for k in span],axis=0))
        if not valid(center) or any(dist(center,inches(pts[k]))>8 for k in span):
            continue
        if dist(center,inches(pts[last+1]))>60:
            continue
        boxes = {}
        for k in span:
            matches = [z for z in rows[k] if z['side']==side and z['score']>=.45
                       and not z['origin'].startswith('corner') and dist(center,z['pos'])<=12]
            if len(matches)==1:
                boxes[k] = matches[0]['box']
        if len(boxes)>=8:
            yield end,center,boxes
            return


def regions(folder,guard,boxes):
    """Warp each camera crop into coordinates of the last reference frame."""
    inv = np.linalg.inv(guard.at(max(boxes)))
    aligned = []
    for k,(a,b,c,d) in boxes.items():
        pts = cv2.perspectiveTransform(np.float64([[[a,b],[c,d]]]),inv@guard.at(k))
        aligned.append(pts.ravel())
    l,t,r,b = np.rint(np.median(aligned,axis=0)).astype(int)
    w,h = r-l,b-t
    if min(w,h)<38 or min(l,t,1920-r,720-b)<8:
        return
    offset = np.array([[1.,0.,6-l],[0.,1.,6-t],[0.,0.,1.]])
    def crop(k):
        return cv2.warpPerspective(image(folder,k),offset@inv@guard.at(k),(int(w+12),int(h+12)))
    return crop


def template(refs,background):
    """Ignore field geometry that remains after the robot departs."""
    ref = np.median(refs,axis=0).astype(np.float32)
    base = np.median(background,axis=0).astype(np.float32)
    h,w = ref.shape[0]-12,ref.shape[1]-12
    bands = []
    for j in range(3):
        y0,y1 = 6+round(h*(.04+j*.30)),6+round(h*(.34+j*.30))
        x0,x1 = 6+round(w*.10),6+round(w*.90)
        target = ref[y0:y1,x0:x1]
        mask = (np.abs(target-base[y0:y1,x0:x1]).max(2)>40).astype('uint8')
        if mask.mean()>=.25 and target[mask>0].std()>=15:
            bands.append((x0,y0,target,mask))
    return bands


def matches(bands,crop):
    good = []
    for x,y,target,mask in bands:
        h,w = target.shape[:2]
        area = crop[y-5:y+h+5,x-5:x+w+5].astype(np.float32)
        scores = cv2.matchTemplate(area,target,cv2.TM_CCOEFF_NORMED,mask=mask)
        scores[~np.isfinite(scores)] = -1
        _,s,_,(u,v) = cv2.minMaxLoc(scores)
        diff = np.abs(target-area[v:v+h,u:u+w]).mean(2)
        if s>=.65 and (diff[mask>0]<25).mean()>=.48:
            good.append((u-5,v-5))
    return len(good)


def supported(hits,start,stop):
    present = [k for k in range(start,stop) if hits.get(k,0)]
    return (len(present)>=.65*(stop-start)
            and sum(hits[k]>=2 for k in present)>=5
            and max(b-a for a,b in zip([start-1]+present,present+[stop]))<=15)


def path_for(grid,team,start,stop,center,hits,rows,side):
    if not supported(hits,start,stop):
        return {}
    last = max(k for k in range(start,stop) if hits.get(k))
    anchors = {start-1:inches(grid[team][start-1]),stop:inches(grid[team][stop])}
    source = {}
    for k in range(start,stop):
        choices = [r for r in rows[k] if r['side']==side and r['score']>=.25
                   and r.get('read') in (None,team) and not r['origin'].startswith('corner')
                   and dist(r['pos'],center)<(15 if k<=last else 26) and valid(r['pos'])]
        if len(choices)==1:
            source[k] = choices[0]
            anchors[k] = tuple(choices[0]['pos'])
        elif hits.get(k):
            anchors[k] = center
    if len(source)<.15*(stop-start):
        return {}
    path = {}
    keys = sorted(anchors)
    for a,b in zip(keys,keys[1:]):
        if dist(anchors[a],anchors[b])>30*(b-a) or not clear(anchors[a],anchors[b]):
            return {}
        for k in range(a+1,min(b+1,stop)):
            p = tuple(x+(y-x)*(k-a)/(b-a) for x,y in zip(anchors[a],anchors[b]))
            if not valid(p) or any(u!=team and k in pts and dist(p,inches(pts[k]))<24
                                   for u,pts in grid.items()):
                return {}
            path[k] = p,source.get(k),hits.get(k,0)
    return path


def locate(data,folder,rows,mask=0):
    guard,grid = guard_for(data),samples(data)
    n = len(rows)
    if data['fps']!=5 or len(data['frames'])!=n:
        raise ValueError('Expected synchronized 5 Hz replay')
    for idx,team in enumerate(data['roster']):
        side = ('blue','red')[idx//3]
        pts = grid[team]
        keys = sorted(pts)
        gaps = [(a+1,b-1) for a,b in zip(keys,keys[1:]) if 21<=b-a<=121]
        if mask:
            gaps = [(a,a+mask-1) for a in range(12,n-mask,mask)
                    if a-1 in pts and a+mask in pts]
        for first,last in gaps:
            for end,center,boxes in seeds(pts,rows,side,first,last):
                if mask and end!=first-1:
                    continue
                start,stop = end+1,last+1
                # Never overwrite an observed series unless its entry violates the speed bound.
                if start<first and (not any(dist(inches(pts[a]),inches(pts[b]))>36*(b-a)+12
                               for a,b in zip(keys,keys[1:]) if end<=a<b<first)):
                    continue
                crop = regions(folder,guard,boxes)
                if crop is None:
                    continue
                control = [j for j in range(0,n,45) if j<end-20 or j>stop+10]
                bands = template([crop(j) for j in boxes],[crop(j) for j in control])
                if len(bands)<2:
                    continue
                hits = {k:matches(bands,crop(k)) for k in range(start,stop)}
                path = path_for(grid,team,start,stop,center,hits,rows,side)
                yield team,start,stop,center,hits,path,crop,bands


def mask_check(data,folder,rows):
    from contact_mask import observed
    grid = samples(data)
    counts = Counter()
    for t,a,b,_,_,path,_,_ in locate(data,folder,rows,mask=35):
        counts['tested_windows']+=1
        if path:
            counts['accepted_windows']+=1
        for k,(pos,box,_) in path.items():
            if not observed(grid[t].get(k)):
                continue
            error = dist(pos,inches(grid[t][k]))
            counts['compared']+=1
            counts['within']+=error<=1/.0254
            counts['sum_error_milli_in']+=round(1000*error)
            if not box:
                counts['no_box']+=1
                counts['no_box_within']+=error<=1/.0254
    return {k:counts[k] for k in ('tested_windows','accepted_windows','compared','within',
                                  'sum_error_milli_in','no_box','no_box_within')}


def apply(data,team,path,refs):
    if not path:
        return Counter()
    if any(team in refs.get(k,{}) and dist(refs[k][team],pos)>1/.0254
           for k,(pos,_,_) in path.items()):
        return Counter()
    track = next(tr for tr in data['tracks'] if tr['team']==team)
    points = {p['t']:p for p in track['points']}
    changes = Counter()
    for k,((x,y),box,bands) in path.items():
        t = data['frames'][k]['t']
        mode = 'stop_box' if box else 'stop_template' if bands else 'stop_motion'
        point = dict(t=t,x=100*x/L,y=100*y/W,method=mode,estimated=True,matching_bands=bands)
        if box:
            point.update(source_id=box['origin'],confidence=box['score'],box=box['box'])
        if t in points:
            changes['replaced']+=1
            track.setdefault('stop_disputed',[]).append(points[t])
        else:
            changes['added']+=1
        changes[mode]+=1
        points[t] = point
    track.setdefault('original_points',track['points'])
    track['points'] = sorted(points.values(),key=lambda p:p['t'])
    return changes


def replay(data,folder,rows,refs):
    if 'stationary_return' in data['summary']:
        raise ValueError('Already evaluated')
    claims = []
    controls = Counter()
    for team,start,stop,_,hits,path,crop,bands in locate(data,folder,rows):
        if not path:
            continue
        for delta in (-350,-200,200,350):
            shifted = {k:matches(bands,crop((k+delta)%len(rows))) for k in hits}
            controls[delta]+=int(supported(shifted,start,stop))
        claims.append((team,path))
    counts = Counter()
    for team,path in claims:
        if any(other is not path and any(t==team or dist(path[k][0],other[k][0])<24
               for k in path.keys()&other.keys()) for t,other in claims):
            continue
        counts.update(apply(data,team,path,refs))
    if counts:
        summary = data['summary']
        summary['stationary_return'] = dict(counts)
        summary['estimated_path_points'] = sum(bool(p.get('estimated'))
            for track in data['tracks'] for p in track['points'])
        methods = Counter(p.get('method','named') for pts in samples(data).values() for p in pts.values())
        summary['coverage_pass'].update(after=sum(methods.values()),methods=dict(methods))
    return {**{k:counts[k] for k in ('added','replaced','stop_box','stop_template','stop_motion')},
            **{f'shift_{k}':controls[k] for k in (-350,-200,200,350)}}


def evaluate(args,q):
    from parallax_audit import load_features
    from identity_benchmark import readable,crosscheck
    data,rows = load_all(args,q)
    folder = args.matches/f'2026cagle_qm{q}'/'frames'
    refs = readable(data,load_features(args.features/str(q),args.main/str(q)))
    before = snapshot(data)
    old = samples(data)
    check = crosscheck(data,refs,lambda k:True)
    start = perf_counter()
    row = dict(qm=q,before=sum(map(len,old.values())),**replay(data,folder,rows,refs))
    print('Recovery',q,round(perf_counter()-start,2),flush=True)
    after = crosscheck(data,refs,lambda k:True)
    diff = compare_local(before,snapshot(data))
    if any(n for key,n in diff.items() if key!='same'):
        raise ValueError('Modified original detector output')
    new = samples(data)
    if any(not set(g)<=set(new[t]) for t,g in old.items()):
        raise ValueError('Dropped a position')
    row.update(source_boxes=diff['same'],after=sum(map(len,new.values())),
               reads=check['visible'],wrong_before=check['wrong'],wrong_after=after['wrong'],
               missed_before=check['missed'],missed_after=after['missed'])
    if row['added']:
        (args.out/f'{q}.json').write_text(json.dumps(data))
    original,_ = load_all(args,q)
    row.update(mask_check(original,folder,rows))
    return row


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('matches','maps','direct','scales','lanes','boxes','features','main','out'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    args.out.mkdir()
    cv2.setNumThreads(1)
    with (args.out/'scores.csv').open('x') as f:
        for q in MATCHES:
            row = evaluate(args,q)
            if q==MATCHES[0]:
                writer = csv.DictWriter(f,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row,flush=True)
