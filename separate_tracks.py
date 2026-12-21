"""Repair contact overlaps without changing observed positions or team names."""
import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from math import cos,dist,pi,sin
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import compare_local
from coverage_recovery import samples
from evaluate_selective import snapshot
from terrain import clear,inches,L,valid,W

MOTION = {'terrain_recovery','smoothed','detour','direct','corner_motion','fragment_motion'}


def weak(point):
    return (point.get('estimated') and (point.get('prior_method') or point.get('method')) in MOTION
            and not point.get('box') and not point.get('separation_inches'))


def overlaps(grid,limit):
    return sum(dist(inches(a[k]),inches(b[k]))<limit for a,b in combinations(grid.values(),2)
               for k in a.keys()&b.keys())


def adjust(p,prev,nxt,others):
    """Find the smallest local detour that keeps the path connected."""
    nearby = [q for q in others if dist(q,p)<45]
    if not any(dist(p,q)<22 for q in nearby):
        return None
    choices = []
    mid = ((prev[0]+nxt[0])/2,(prev[1]+nxt[1])/2)
    for radius in range(2,23,2):
        if choices and radius**2>min(choices)[0]:
            break
        for i in range(32):
            angle = 2*pi*i/32
            q = p[0]+radius*cos(angle),p[1]+radius*sin(angle)
            if any(dist(q,r)<22.01 for r in nearby):
                continue
            if max(dist(q,prev),dist(q,nxt))>36 or not valid(q):
                continue
            if clear(prev,q) and clear(q,nxt):
                choices.append((radius**2+dist(mid,q)**2,q))
    return min(choices)[1] if choices else None


def separate(data):
    if data['fps']!=5:
        raise ValueError('Requires 5 Hz positions')
    grid = samples(data)
    count = 0
    for k in range(1,len(data['frames'])-1):
        for t,pts in sorted(grid.items()):
            if k not in pts or not weak(pts[k]) or k-1 not in pts or k+1 not in pts:
                continue
            p = inches(pts[k])
            others = [inches(r[k]) for u,r in grid.items() if u!=t and k in r]
            q = adjust(p,inches(pts[k-1]),inches(pts[k+1]),others)
            if q is not None:
                pts[k].update(x=q[0]*100/L,y=q[1]*100/W,separation_inches=dist(p,q),
                              prior_position_inches=p)
                count+=1
    return count


def run(transform):
    p = argparse.ArgumentParser()
    for name in ('maps','out'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    with (args.out/'scores.csv').open('x') as f:
        for q in MATCHES:
            data = json.loads((args.maps/f'{q}.json').read_text())
            old = snapshot(data)
            grid = samples(data)
            row = dict(qm=q,before16=overlaps(grid,16),before22=overlaps(grid,22))
            row.update(changed=transform(data),after16=overlaps(grid,16),after22=overlaps(grid,22))
            check = compare_local(old,snapshot(data))
            if any(n for key,n in check.items() if key!='same'):
                raise ValueError('Changed source observations')
            row['source_boxes'] = check['same']
            (args.out/f'{q}.json').write_text(json.dumps(data))
            if q==MATCHES[0]:
                writer = csv.DictWriter(f,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            print(row,flush=True)


if __name__=='__main__':
    run(separate)
