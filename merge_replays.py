"""Conservative gap-only merge of two synchronized maps, preserving raw observations."""
import argparse
from collections import Counter
from itertools import groupby
import json
from math import dist
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import compare_local
from coverage_recovery import samples
from evaluate_selective import snapshot
from terrain import clear, inches, valid


def merge(base, alternative):
    if (base['frames']!=alternative['frames'] or base['roster']!=alternative['roster']
            or base['fps']!=5 or alternative['fps']!=5):
        raise ValueError('Mismatched source frames, teams or time grid')
    before = samples(base)
    other = samples(alternative)
    routes = []
    for team,known in before.items():
        for _,group in groupby(enumerate(sorted(other[team].keys()-known.keys())),
                               lambda pair:pair[1]-pair[0]):
            keys = [k for _,k in group]
            anchors = [k for k in (keys[0]-1,keys[-1]+1) if k in known]
            if not anchors or (len(anchors)==1 and len(keys)>5):
                continue
            if any(k not in other[team] or
                   dist(inches(known[k]),inches(other[team][k]))>16 for k in anchors):
                continue
            route = {k:inches(other[team][k]) for k in keys}
            if any(not valid(pos) or any(k in p and dist(pos,inches(p[k]))<22
                   for p in before.values()) for k,pos in route.items()):
                continue
            path = route | {k:inches(known[k]) for k in anchors}
            ordered = [path[k] for k in sorted(path)]
            if any(dist(a,b)>36.01 or not clear(a,b) for a,b in zip(ordered,ordered[1:])):
                continue
            if not all(other[team][k].get('estimated') for k in keys):
                continue
            routes.append((team,route))
    tracks = {t['team']:t for t in base['tracks']}
    added = Counter()
    for team,route in routes:
        if any(team!=t and any(dist(route[k],second[k])<22 for k in route.keys()&second.keys())
               for t,second in routes):
            continue
        track = tracks[team]
        track['points'] = sorted(track['points']+[dict(other[team][k],secondary_pass=True)
                                 for k in route],key=lambda p:p['t'])
        added[team] += len(route)
    summary = base['summary']
    summary['secondary_additions'] = dict(added)
    summary['estimated_path_points'] = sum(bool(p.get('estimated'))
        for t in base['tracks'] for p in t['points'])
    counts = Counter(p.get('method','named') for points in samples(base).values()
                     for p in points.values())
    summary['coverage_pass'].update(after=sum(counts.values()),methods=dict(counts))
    summary['supplemental_direct'] = alternative['summary']['coverage_pass']['direct_candidates']
    return added


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('base','alternative','out'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    for q in MATCHES:
        base,alt = (json.loads((folder/f'{q}.json').read_text())
                    for folder in (args.base,args.alternative))
        old = snapshot(base)
        added = merge(base,alt)
        check = compare_local(old,snapshot(base))
        if any(n for k,n in check.items() if k!='same'):
            raise ValueError('Changed original boxes')
        print(q,check['same'],base['summary']['coverage_pass']['after'],dict(added),flush=True)
        (args.out/f'{q}.json').write_text(json.dumps(base))
