"""Five-second holdout check of visual matches, independent of predicted track names."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from benchmark_crabbots import MATCHES
from coverage_recovery import guard_for
from parallax_audit import load_features, rank
from parallax_relabel import distinctive


def predictions(data,items):
    guard = guard_for(data)
    x,y = data['calibration']['crop'][:2]
    unique = defaultdict(list)
    for k,_,(a,b,c,d),side,r,v in items:
        if side is None or not r or r['team']!=r['read'] or r['p']<.98:
            continue
        teams = data['roster'][:3] if side=='blue' else data['roster'][3:]
        if r['team'] in teams and not guard.reason(k,(x+a,y+b,x+c,y+d)):
            unique[k,r['team']].append((teams,v))
    for fold in range(5):
        gallery = defaultdict(list)
        pending = []
        for (k,t),entries in unique.items():
            if len(entries)!=1:
                continue
            teams,v = entries[0]
            if k//25%5==fold:
                pending.append((k,t,teams,v))
            else:
                gallery[t].append((k,v))
        for k,t,teams,v in pending:
            ranked = rank(v,k,teams,gallery)
            yield t,ranked[0][0] if distinctive(ranked) else None


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('maps','features','detections','output'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    with args.output.open('x') as f:
        for q in MATCHES:
            data = json.loads((args.maps/f'{q}.json').read_text())
            items = load_features(args.features/str(q),args.detections/str(q))
            pairs = list(predictions(data,items))
            row = dict(qm=q,readable=len(pairs),agree=sum(t==u for t,u in pairs),
                       disagree=sum(u is not None and t!=u for t,u in pairs),
                       abstain=sum(u is None for _,u in pairs))
            if q==MATCHES[0]:
                writer = csv.DictWriter(f,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            print(row,flush=True)
