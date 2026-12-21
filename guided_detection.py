"""Generate cropped detector queries. No predicted position counts as a detection."""
import argparse
import json
from math import dist
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmark_crabbots import MATCHES
from coverage_recovery import guard_for,samples
from terrain import inches,L,W


def missing(data,rows):
    grid = samples(data)
    for k,obs in enumerate(rows):
        if len(obs)>=6:
            continue
        pts = {t:inches(p[k]) for t,p in grid.items() if k in p}
        if len(pts)<=len(obs):
            continue
        costs = np.array([[dist(p,z['pos']) for z in obs] for p in pts.values()])
        ii,jj = linear_sum_assignment(np.where(costs<=36,costs,1000))
        if any(costs[i,j]>36 for i,j in zip(ii,jj)):
            continue
        for i,(t,p) in enumerate(pts.items()):
            if i in ii:
                continue
            side = 'blue' if t in data['roster'][:3] else 'red'
            if sum(z['side']==side for z in obs)<3:
                yield k,t,p,side


def queries(data,rows):
    guard = guard_for(data)
    for k,t,(x,y),side in missing(data,rows):
        a,b,d = np.linalg.solve(guard.at(k),[100*x/L,100*(y+15)/W,1.])
        left = max(0,min(1536,round(a/d)-192))
        top = max(0,min(464,round(b/d)-172))
        yield dict(k=k,team=t,pos=[x,y],side=side,left=left,top=top)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('maps','chosen','output'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True)
    for q in MATCHES:
        data,rows = [json.loads((folder/f'{q}.json').read_text()) for folder in (args.maps,args.chosen)]
        assert len(rows)==len(data['frames'])==815
        tasks = list(queries(data,rows))
        (args.output/f'{q}.json').write_text(json.dumps(tasks))
        print(q,len(tasks),flush=True)
