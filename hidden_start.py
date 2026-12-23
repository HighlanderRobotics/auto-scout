"""Low-confidence position estimates for a robot emerging from the far trench."""
import argparse
from collections import Counter
import csv
import json
from math import dist
from pathlib import Path

import cv2
import numpy as np

from benchmark_crabbots import MATCHES
from compare_runs import compare_local
from coverage_recovery import guard_for, samples
from evaluate_selective import snapshot
from terrain import clear, HUB_FACE, inches, L, valid, W


def orient(cam,x,y):
    return (L-x if cam else x,y)


def gates(data,folder,cam,stop):
    """Measure moving foreground on both sides of the occluded lane in the main view."""
    guard = guard_for(data)
    strips = []
    for k in range(stop):
        image = cv2.imread(str(folder/f'f_{k:04d}.jpg'),cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape!=(1080,1920):
            raise ValueError('Expected original Glendale broadcast frames')
        row = []
        for x in (HUB_FACE+80,HUB_FACE-70):
            def pixel(y):
                u,v,w = np.linalg.solve(guard.at(k),[100*orient(cam,x,y)[0]/L,100*(y+15)/W,1])
                return round(u/w),round(v/w)
            u,b = pixel(95)
            _,a = pixel(15)
            if not (19<=u<=1901 and 38<=a<b<=720):
                raise ValueError('Far trench outside the main view')
            row.append(cv2.resize(image[a-38:b,u-19:u+19],(38,94)))
        strips.append(row)
    pixels = np.asarray(strips,dtype=np.float32)
    change = np.abs(pixels-np.median(pixels[:120],axis=0))
    return (change>45).mean(axis=(2,3))


def candidate(points,cam):
    """Require a continuous observed exit from the starting zone after auto."""
    if not points:
        return None
    start = min(points)
    if not 120<=start<=145 or any(k not in points for k in range(start,start+8)):
        return None
    path = [orient(cam,*inches(points[k])) for k in range(start,start+8)]
    x,y = path[0]
    if not (90<=x<=190 and 15<=y<=65 and path[-1][0]>=220):
        return None
    if any(b[0]<a[0]-6 or dist(a,b)>36 or b[1]>80 for a,b in zip(path,path[1:])):
        return None
    named = [p for k,p in points.items() if start<=k<start+8 and not p.get('estimated')
             and not p.get('bridged') and p.get('confidence',0)>=.65]
    if len(named)<2:
        return None
    return start


def supported(motion,start):
    return (motion.shape==(start+8,2) and np.max(motion[:start])<.12
            and np.max(motion[start:,1])<.12 and np.max(motion[start:,0])>.20)


def propose(grid,t,cam,rows,start):
    x,y = orient(cam,*inches(grid[t][start]))
    at_rest = HUB_FACE-15
    steps = max(1, int(np.ceil(abs(x-at_rest)/16)))
    route = {}
    for k in range(start):
        for r in rows[k]:
            u,v = orient(cam,*r['pos'])
            if (not r['origin'].startswith('corner') and r['score']>=.45 and
                    65<u<260 and v<90):
                return {}
        f = max(0,1-(start-k)/steps)
        pos = orient(cam,at_rest+f*(x-at_rest),y)
        if not valid(pos) or any(k in pts and dist(pos,inches(pts[k]))<30
                                 for pts in grid.values()):
            return {}
        route[k] = pos
    path = list(route.values())+[inches(grid[t][start])]
    if any(dist(a,b)>36 or not clear(a,b) for a,b in zip(path,path[1:])):
        return {}
    return route


def recover(data,rows,folder):
    if data['fps']!=5 or len(rows)!=len(data['frames']) or any(
            abs(frame['t']-k/5)>.001 for k,frame in enumerate(data['frames'])):
        raise ValueError('Expected synchronized 5 Hz frames')
    grid = samples(data)
    counts = {}
    for cam in (0,1):
        roster = data['roster'][3*cam:3*cam+3]
        unknown = [t for t in roster if not grid[t] or min(grid[t])>=120]
        if len(unknown)!=1:
            continue
        team = unknown[0]
        start = candidate(grid[team],cam)
        if start is None:
            continue
        route = propose(grid,team,cam,rows,start)
        if not route:
            continue
        motion = gates(data,folder,cam,start+8)
        if not supported(motion,start):
            continue
        track = next(t for t in data['tracks'] if t['team']==team)
        points = [dict(t=data['frames'][k]['t'],x=100*x/L,y=100*y/W,estimated=True,
                       method='hidden_start',confidence_level='low',anchor_t=start/5)
                  for k,(x,y) in route.items()]
        track['points'] = points+track['points']
        counts[team] = dict(added=len(points),prior_change=float(motion[:start].max()),
                            exit_change=float(motion[start:,0].max()))
    if counts:
        summary = data['summary']
        summary['hidden_start'] = counts
        summary['estimated_path_points'] = sum(bool(p.get('estimated'))
            for track in data['tracks'] for p in track['points'])
        methods = Counter(p.get('method','named') for pts in samples(data).values() for p in pts.values())
        summary['coverage_pass'].update(after=sum(methods.values()),methods=dict(methods))
    return counts


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('maps','direct','scales','lanes','matches','out'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    scores = []
    for q in MATCHES:
        data,rows,scales,lanes = [json.loads((folder/f'{q}.json').read_text())
            for folder in (args.maps,args.direct,args.scales,args.lanes)]
        for additions in (scales,lanes):
            for k,boxes in additions.items():
                rows[int(k)].extend(boxes)
        old = snapshot(data)
        grid = samples(data)
        counts = recover(data,rows,args.matches/f'2026cagle_qm{q}/frames')
        new = samples(data)
        check = compare_local(old,snapshot(data))
        if any(n for key,n in check.items() if key!='same') or any(
                new[t][k]!=point for t,pts in grid.items() for k,point in pts.items()):
            raise ValueError('Changed existing observations')
        scores.append(dict(qm=q,source_boxes=check['same'],before=sum(map(len,grid.values())),
                           added=sum(v['added'] for v in counts.values()),after=sum(map(len,new.values()))))
        print(scores[-1],counts,flush=True)
        (args.out/f'{q}.json').write_text(json.dumps(data))
    with (args.out/'scores.csv').open('x') as f:
        writer = csv.DictWriter(f,scores[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(scores)
