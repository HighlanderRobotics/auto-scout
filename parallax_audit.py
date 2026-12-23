"""Associate bumper readings with cached V5 robots and audit map names.

A held-out S1 read is a cross-check, never a ground-truth label. Appearance
ranking excludes references within five seconds of the query.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import dist
from pathlib import Path

import numpy as np

from coverage_recovery import guard_for, samples
from terrain import inches


def pair_indices(boxes):
    robots = [i for i,b in enumerate(boxes) if b[5] == 1 and b[4] >= .1]
    bumpers = [j for j,b in enumerate(boxes) if b[5] in (3,4) and b[4] >= .2]
    pairs = []
    for i in robots:
        a,b,c,d,score,_ = boxes[i]
        for j in bumpers:
            x,y,u,v,s,_ = boxes[j]
            area = (u-x)*(v-y)
            if area <= 0 or not b+.35*(d-b) < (y+v)/2 <= d+5:
                continue
            overlap = max(0,min(c,u)-max(a,x))*max(0,min(d+5,v)-max(b,y))/area
            if overlap >= .6:
                pairs.append((overlap*s*score,i,j))
    links, used = {}, set()
    for _,i,j in sorted(pairs, reverse=True):
        if i not in links and j not in used:
            used.add(j)
            links[i] = j
    return links


def load_features(folder, cache, partial=False):
    files = sorted(folder.glob('[0-9]*.npz'))
    if not files or (not partial and [int(f.stem) for f in files]!=list(range(0,815,16))):
        raise ValueError('Missing identity feature chunks')
    for f in files:
        raw = (cache/f.with_suffix('.json').name).read_bytes()
        with np.load(f,allow_pickle=False) as data:
            if str(data['digest'])!=hashlib.sha256(raw).hexdigest():
                raise ValueError('Mismatched feature cache')
            frames = json.loads(raw)
            reads = {(r['frame'],r['index']):r for r in json.loads(str(data['bumpers']))}
            metadata = json.loads(str(data['robots']))
            vectors = data['vectors'].astype('float32')
            links = {int(k):pair_indices(rows) for k,rows in frames.items()}
            for m,v in zip(metadata,vectors,strict=True):
                k,i = m['frame'],m['index']
                j = links[k].get(i)
                frame = frames[str(k)]
                color = ('blue' if frame[j][5]==3 else 'red') if j is not None else None
                yield k,i,frame[i][:4],color,reads.get((k,j)),v


def rank(vector, k, teams, bank):
    scores = {}
    for team in teams:
        # One crop per second prevents duplicate views dominating a prototype.
        retained = {}
        for t,v in bank[team]:
            if abs(k-t)>25:
                retained.setdefault(t//5,v)
        if len(retained)<2:
            return None
        sims = sorted((float(v@vector) for v in retained.values()), reverse=True)
        scores[team] = sum(sims[:2])/2
    return sorted(scores.items(), key=lambda item:-item[1])


def audit(data, features):
    grid = samples(data)
    guard = guard_for(data)
    x,y = data['calibration']['crop'][:2]
    bank = defaultdict(list)
    counts = Counter()
    points = []
    for k,i,(a,b,c,d),side,read,v in features:
        counts['vectors'] += 1
        if not read or not read['team']:
            continue
        counts['accepted'] += 1
        team = read['team']
        pool = data['roster'][:3] if side=='blue' else data['roster'][3:]
        if team not in pool or read['p']<.98 or read['read']!=team:
            continue
        box = (x+a,y+b,x+c,y+d)
        if guard.reason(k,box):
            continue
        u,w = guard.floor(k,box)
        pos = (u,w-15)
        bank[team].append((k,v))
        points.append((k,team,pool,v,pos))
    for k,team,pool,v,pos in points:
        counts['strict'] += 1
        nearest = sorted((dist(pos,inches(pts[k])),t) for t,pts in grid.items() if k in pts)
        if not nearest or nearest[0][0]>24:
            counts['no_match'] += 1
        elif len(nearest)>1 and nearest[1][0]-nearest[0][0]<12:
            counts['ambiguous'] += 1
        elif nearest[0][1]==team:
            counts['agree'] += 1
        else:
            counts[f"conflict_{nearest[0][1]}_read_{team}"] += 1
        ranked = rank(v,k,pool,bank)
        if ranked:
            counts['ranked'] += 1
            counts['rank_agree'] += ranked[0][0]==team
    return dict(counts),{t:len(bank[t]) for t in data['roster']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('maps','features','detections'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--matches',nargs='+',required=True)
    args = parser.parse_args()
    for q in args.matches:
        data = json.loads((args.maps/f'{q}.json').read_text())
        features = load_features(args.features/q,args.detections/q,args.partial)
        print(q,*audit(data,features),flush=True)
