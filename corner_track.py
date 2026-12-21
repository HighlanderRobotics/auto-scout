"""Reconnect an interior gap using a number-confirmed corner track and field constraints."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import groupby
import json
from math import dist
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import compare_local
from coverage_recovery import samples
from evaluate_coverage_recovery import read_extra
from evaluate_selective import snapshot
from parallax_fusion import camera_rows,validate,project
from terrain import L,W,inches,clear,valid


def route(anchors,occupied,*,handoff=None):
    """Use a bounded grid search for the minimum adjustment to clear nearby robots."""
    idx = sorted(anchors)
    states = {anchors[idx[0]]:(0,[])}
    for a,b in zip(idx,idx[1:]):
        limit = 120 if handoff and (a==idx[0] or b==idx[-1]) and b-a<=4 else 65
        if b-a>16 or dist(anchors[a],anchors[b])>min(limit,30*(b-a)):
            return {}
        for k in range(a+1,b+1):
            f = (k-a)/(b-a)
            x,y = (s+(t-s)*f for s,t in zip(anchors[a],anchors[b]))
            radius = 0 if k==idx[-1] else 9 if k in anchors else 21
            candidates = {}
            for dx in range(-radius,radius+1,3):
                for dy in range(-radius,radius+1,3):
                    p = (x+dx,y+dy)
                    if dx**2+dy**2>radius**2:
                        continue
                    if k!=idx[-1] and (not valid(p) or any(dist(p,r)<24 for r in occupied[k])):
                        continue
                    residual = dist(p,handoff[k]) if handoff and k in handoff else 0.
                    if residual>1/.0254:
                        continue
                    possible = [(cost+.1*dist(p,q)**2,q) for q,(cost,_) in states.items()
                                if dist(p,q)<=36 and clear(p,q)]
                    if possible:
                        cost,parent = min(possible)
                        candidates[p] = (cost+dx**2+dy**2+residual**2,states[parent][1]+[p])
            states = candidates
            if not states:
                return {}
    return dict(zip(range(idx[0]+1,idx[-1]),next(iter(states.values()))[1][:-1],strict=True))


def tracks(data,base,cache,reads):
    grid = samples(data)
    numbers = {}
    for r in reads:
        o = r['ocr']
        if o['team'] and o['team']==o['read'] and o['p']>=.98:
            numbers[r['k'],tuple(r['box'])] = o['team']
    for cam in (0,1):
        source = list(camera_rows(cache,cam))
        mat,_ = validate(base,source,cam)
        if mat is None:
            continue
        pool = defaultdict(list)
        for k,uv,side,score,box in source:
            pt = project(uv,mat)
            if pt and score>=.45:
                pos = (L-pt[0] if cam else pt[0],pt[1])
                pool[k,side].append((pos,box,numbers.get((k,tuple(box)))))
        for i,t in enumerate(data['roster']):
            pts = grid[t]
            side = 'blue' if i<3 else 'red'
            for a,b in zip(sorted(pts),sorted(pts)[1:]):
                if not 6<=b-a<=50:
                    continue
                def single(k):
                    choices = pool[k,side]
                    if len(choices)==1 and choices[0][2] in (None,t):
                        return choices[0]
                if any(not single(k) or dist(single(k)[0],inches(pts[k]))>18 for k in (a,b)):
                    continue
                hits = {k:single(k) for k in range(a+1,b) if single(k)}
                if len(hits)<.4*(b-a-1) or sum(r[2]==t for r in hits.values())<2:
                    continue
                if any(pool[k,side] and not single(k) for k in range(a+1,b)):
                    continue
                occupied = {k:[inches(p[k]) for p in grid.values() if k in p] for k in range(a+1,b)}
                anchors = {k:r[0] for k,r in hits.items()}
                anchors.update({k:inches(pts[k]) for k in (a,b)})
                path = route(anchors,occupied)
                if path:
                    yield t,cam,hits,path


def restore(data,base,cache,reads):
    if (data['roster']!=base['roster'] or data['frames']!=base['frames']
            or data['fps']!=5 or set(cache)!=set(range(len(data['frames'])))):
        raise ValueError('Mismatched source maps or camera times')
    proposals = list(tracks(data,base,cache,reads))
    changes = Counter()
    for t,cam,hits,path in proposals:
        if any(other is not path and any(t==name or dist(path[k],other[k])<24
                    for k in path.keys()&other.keys()) for name,_,_,other in proposals):
            continue
        track = next(tr for tr in data['tracks'] if tr['team']==t)
        for k,(x,y) in path.items():
            method = 'corner_track' if k in hits else 'corner_motion'
            p = dict(t=data['frames'][k]['t'],x=x*100/L,y=y*100/W,estimated=True,method=method)
            if k in hits:
                pos,box,number = hits[k]
                p.update(box=box,source_id=f'corner{cam}',number=number,measurement_inches=pos)
            track['points'].append(p)
            changes[method]+=1
        track['points'].sort(key=lambda p:p['t'])
    if changes:
        summary = data['summary']
        summary['estimated_path_points'] = sum(bool(p.get('estimated'))
            for track in data['tracks'] for p in track['points'])
        methods = Counter(p.get('method','named') for pts in samples(data).values() for p in pts.values())
        summary['coverage_pass'].update(after=sum(methods.values()),methods=dict(methods))
    return changes


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('maps','base','corners','reads','out'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    with (args.out/'scores.csv').open('x') as f:
        for q in MATCHES:
            data,base = [json.loads((folder/f'{q}.json').read_text()) for folder in (args.maps,args.base)]
            reads = [json.loads(line) for line in (args.reads/f'{q}.jsonl').read_text().splitlines()]
            before = snapshot(data)
            old = samples(data)
            changes = restore(data,base,read_extra(args.corners/str(q)),reads)
            check = compare_local(before,snapshot(data))
            new = samples(data)
            if any(n for key,n in check.items() if key!='same') or any(
                    new[t][k]!=v for t,ps in old.items() for k,v in ps.items()):
                raise ValueError('Changed existing observations')
            row = dict(qm=q,source_boxes=check['same'],before=sum(map(len,old.values())),
                       sightings=changes['corner_track'],motion=changes['corner_motion'],
                       after=sum(map(len,new.values())))
            (args.out/f'{q}.json').write_text(json.dumps(data))
            if q==MATCHES[0]:
                writer = csv.DictWriter(f,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            print(row,flush=True)
