"""Chronological identity benchmark, including disagreements added and removed."""
import argparse
import csv
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import compare_local
from evaluate_selective import snapshot
from parallax_audit import load_features
from parallax_relabel import check, evidence, holdout, relabel
from review_crossings import build
from coverage_recovery import guard_for, samples
from score_visible_identity import score_frame
from terrain import inches


def readable(data, items):
    """Select before looking at any predicted position, including for missing tracks."""
    guard = guard_for(data)
    x,y = data['calibration']['crop'][:2]
    seen = defaultdict(list)
    for k,_,(a,b,c,d),side,r,_ in items:
        if side not in ('red','blue') or not r or r['p']<.98 or r['team']!=r['read']:
            continue
        pool = data['roster'][:3] if side=='blue' else data['roster'][3:]
        box = x+a,y+b,x+c,y+d
        if r['team'] in pool and not guard.reason(k,box):
            u,v = guard.floor(k,box)
            seen[k,r['team']].append((u,v-15))
    refs = defaultdict(dict)
    for (k,t),points in seen.items():
        if len(points)==1:
            refs[k][t] = points[0]
    return refs


def crosscheck(data, refs, include):
    grid = samples(data)
    total = Counter()
    for k,reference in refs.items():
        if include(k):
            positions = {t:inches(points[k]) for t,points in grid.items() if k in points}
            total.update(score_frame(reference,positions))
    return total


def evaluate(maps, features, detections, matches, out, q, lanes=None, seconds=1, visual=False):
    original=json.loads((maps/f'{q}.json').read_text())
    data=deepcopy(original)
    items=list(load_features(features/str(q),detections/str(q)))
    refs=readable(data,items)
    before=crosscheck(data,refs,lambda k:True)
    after=Counter()
    def observe(revised,hidden):
        after.update(crosscheck(revised,refs,hidden))
    held=holdout(data,items,seconds=seconds,observe=observe,visual=visual)
    assert after['visible']==before['visible']==sum(map(len,refs.values()))
    assert after['missed']==before['missed']
    assert held['old_conflicts']-held['fixed']+held['introduced']==held['new_conflicts']
    votes=evidence(data,items)
    relabel(data,evidence(data,items,visual=True) if visual else votes,visual=visual)
    fitted=check(data,votes)
    assert held['checked']==fitted['checked']
    raw=compare_local(snapshot(original),snapshot(data))
    if any(n for key,n in raw.items() if key!='same'):
        raise ValueError('Changed original detections')
    extra=json.loads((lanes/f'{q}.json').read_text()) if lanes else None
    windows=build(original,data,matches/f'2026cagle_qm{q}/frames',out/f'QM{q}.html',extra)
    (out/f'{q}.json').write_text(json.dumps(data))
    return dict(qm=q,source_boxes=raw['same'],intervals=len(windows),
                relabeled=sum(data['summary']['parallax_relabel'].values()),
                checked=held['checked'],before=held['old_conflicts'],fixed=held['fixed'],
                introduced=held['introduced'],after=held['new_conflicts'],
                fitted_conflicts=fitted['new_conflicts'],readable=after['visible'],
                unmatched=after['missed'],wrong_before=before['wrong'],
                wrong_after=after['wrong'],agreed=after['correct'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('maps','features','detections','matches','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--lanes',type=Path)
    p.add_argument('--visual',action='store_true')
    p.add_argument('--seconds',type=int,choices=(1,5,10),default=1)
    p.add_argument('--only',nargs='+',type=int,default=MATCHES)
    args=p.parse_args()
    args.out.mkdir(parents=True)
    with (args.out/'scores.csv').open('x') as f:
        for index,q in enumerate(args.only):
            row=evaluate(args.maps,args.features,args.detections,args.matches,args.out,q,args.lanes,args.seconds,args.visual)
            if index==0:
                writer=csv.DictWriter(f,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row,flush=True)
