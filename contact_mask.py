"""Hide short directly observed path sections and measure errors during close passes."""
import argparse
from collections import Counter
import csv
from math import dist
from pathlib import Path
import json
from statistics import mean

from benchmark_crabbots import MATCHES
from coverage_recovery import samples
from score_visible_identity import score_frame
from separate_tracks import adjust
from velocity_bridge import curve,isolated
from terrain import inches,plan,interpolate


def observed(p):
    return (p and not p.get('estimated') and not p.get('bridged') and
            p.get('confidence',0)>=.6 and not str(p.get('source_id')).endswith(':None'))


def evaluate(data,velocity=False):
    grid = samples(data)
    scores = Counter()
    old,new = [],[]
    for t,pts in grid.items():
        # One-second nonoverlapping masks, with a visible endpoint on each side.
        for a in range(0,len(data['frames'])-6,6):
            b = a+6
            if not all(observed(pts.get(k)) for k in range(a,b+1)):
                continue
            path = plan(inches(pts[a]),inches(pts[b]),(b-a)/5)
            if not path:
                continue
            estimates = {k:interpolate(path,(k-a)/(b-a)) for k in range(a,b+1)}
            proposal = curve(pts,a,b) if velocity else {}
            if velocity and not isolated(grid,t,proposal,estimates):
                proposal = {}
            for k in range(a+1,b):
                scores['masked']+=1
                others = {u:inches(p[k]) for u,p in grid.items() if u!=t and k in p}
                p = estimates[k]
                q = proposal.get(k) if velocity else adjust(p,estimates[k-1],estimates[k+1],list(others.values()))
                if q is None or dist(p,q)<.01:
                    continue
                estimates[k] = q
                ref = {t:inches(pts[k])}
                old.append(dist(p,ref[t]))
                new.append(dist(q,ref[t]))
                for name,pos in [('before',p),('after',q)]:
                    counts = score_frame(ref,{**others,t:pos})
                    scores[name+'_wrong']+=counts['wrong']
                    scores[name+'_miss']+=counts['missed']
    return dict(masked=scores['masked'],changed=len(old),
                error_before=round(mean(old),3) if old else '',
                error_after=round(mean(new),3) if new else '',
                improved=sum(y<x for x,y in zip(old,new)),
                before_wrong=scores['before_wrong'],after_wrong=scores['after_wrong'],
                before_miss=scores['before_miss'],after_miss=scores['after_miss'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('maps',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--velocity',action='store_true')
    args = p.parse_args()
    with args.out.open('x') as f:
        for q in MATCHES:
            row = dict(qm=q,**evaluate(json.loads((args.maps/f'{q}.json').read_text()),args.velocity))
            if q==MATCHES[0]:
                writer = csv.DictWriter(f,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            print(row,flush=True)
