"""Reconnect unclaimed detection fragments to the end of long occlusions."""
import argparse
import csv
from collections import Counter
from itertools import groupby
import json
from math import dist
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import compare_local
from coverage_recovery import samples
from evaluate_selective import snapshot
from terrain import clear, inches, L, valid, W


def bridge(grid, team, a, b, start, end):
    if dist(start,end)>min(65,30*(b-a)) or not clear(start,end):
        return None
    result = {}
    for k in range(a,b):
        p = tuple(x+(y-x)*(k-a)/(b-a) for x,y in zip(start,end))
        if not valid(p) or any(k in pts and dist(inches(pts[k]),p)<24
                               for t,pts in grid.items() if t!=team):
            return None
        result[k] = p
    return result


def suffix(grid, team, side, rows, keys):
    """Only extend to a cluster of sightings. Never span a long unseen interval."""
    end = keys[-1]+1
    if end not in grid[team]:
        return {}
    current = inches(grid[team][end])
    path = {}
    sightings = {}
    for k in reversed(keys):
        if end-k>10:
            break
        options = []
        for r in rows[k]:
            if r['side']!=side or r['score']<.45 or r.get('read') not in (None,team):
                continue
            pos = r['pos']
            if any(k in pts and dist(inches(pts[k]),pos)<36 for pts in grid.values()):
                continue
            segment = bridge(grid,team,k,end,pos,current)
            if segment:
                options.append((segment,r))
        if len(options)>1:
            break
        if options:
            segment,r = options[0]
            path.update(segment)
            sightings[k] = r
            current,end = r['pos'],k
    if len(sightings)<5 or len(sightings)<.4*len(path):
        return {}
    if end-1 in grid[team]:
        previous = inches(grid[team][end-1])
        if dist(previous,current)>36 or not clear(previous,current):
            return {}
    return {k:(p,sightings.get(k)) for k,p in path.items()}


def restore(data,rows):
    if len(rows)!=len(data['frames']) or data['fps']!=5:
        raise ValueError('Expected synchronized 5 Hz boxes')
    grid = samples(data)
    additions = {}
    for i,t in enumerate(data['roster']):
        missing = sorted(set(range(len(rows)))-grid[t].keys())
        for _,group in groupby(enumerate(missing),lambda x:x[1]-x[0]):
            keys = [k for _,k in group]
            if len(keys)<15:
                continue
            path = suffix(grid,t,'blue' if i<3 else 'red',rows,keys)
            if path:
                additions[t,keys[0]] = path
    counts = Counter()
    tracks = {t['team']:t for t in data['tracks']}
    for (t,start),path in additions.items():
        if any(t!=other and any(dist(path[k][0],second[k][0])<36
               for k in path.keys()&second.keys()) for (other,_),second in additions.items()):
            continue
        track = tracks[t]
        for k,((x,y),box) in path.items():
            method = 'fragment_box' if box else 'fragment_motion'
            p = dict(t=data['frames'][k]['t'],x=x*100/L,y=y*100/W,estimated=True,method=method)
            if box:
                p.update(source_id=box['origin'],box=box['box'],confidence=box['score'])
            track['points'].append(p)
            counts[method]+=1
        track['points'].sort(key=lambda p:p['t'])
    summary = data['summary']
    summary['estimated_path_points'] = sum(bool(p.get('estimated'))
        for track in data['tracks'] for p in track['points'])
    methods = Counter(p.get('method','named') for pts in samples(data).values() for p in pts.values())
    summary['coverage_pass'].update(after=sum(methods.values()),methods=dict(methods))
    return counts


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('maps','direct','out'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    scores = []
    for q in MATCHES:
        data,rows = [json.loads((folder/f'{q}.json').read_text()) for folder in (args.maps,args.direct)]
        old = snapshot(data)
        before = sum(map(len,samples(data).values()))
        counts = restore(data,rows)
        check = compare_local(old,snapshot(data))
        if any(n for key,n in check.items() if key!='same'):
            raise ValueError('Changed source boxes')
        scores.append(dict(qm=q,source_boxes=check['same'],before=before,
                           sightings=counts['fragment_box'],motion=counts['fragment_motion'],
                           after=data['summary']['coverage_pass']['after']))
        print(scores[-1],flush=True)
        (args.out/f'{q}.json').write_text(json.dumps(data))
    with (args.out/'scores.csv').open('x') as f:
        writer = csv.DictWriter(f,scores[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(scores)
