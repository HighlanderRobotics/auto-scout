"""Cross-check maps against roster-number reads from registered corner views."""
import argparse
import csv
from collections import Counter,defaultdict
import json
from math import dist
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import compare_local
from corner_digits import registered_queries
from coverage_recovery import samples
from evaluate_coverage_recovery import read_extra
from evaluate_selective import snapshot
from identity_benchmark import readable
from parallax_audit import load_features
from parallax_fusion import camera_rows,validate,project
from score_visible_identity import score_frame
from terrain import L,inches


def references(base,cache,items):
    if [{k:v for k,v in r.items() if k!='ocr'} for r in items]!=list(registered_queries(base,cache)):
        raise ValueError('Incomplete or mismatched corner reads')
    positions = {}
    for cam in (0,1):
        source = list(camera_rows(cache,cam))
        mat,_ = validate(base,source,cam)
        if mat is None:
            continue
        for k,uv,side,_,box in source:
            p = project(uv,mat)
            if p is not None:
                positions[k,tuple(box)] = (L-p[0] if cam else p[0],p[1])
    refs = defaultdict(list)
    for item in items:
        k = item['k']
        r = item['ocr']
        teams = base['roster'][:3] if item['side']=='blue' else base['roster'][3:]
        if r['team'] in teams and r['team']==r['read'] and r['p']>=.98:
            refs[k,r['team']].append(positions[k,tuple(item['box'])])
    return {pair:v[0] for pair,v in refs.items() if len(v)==1}


def assess(data,refs):
    grid = samples(data)
    total = Counter()
    by_frame = defaultdict(dict)
    for (k,t),pos in refs.items():
        by_frame[k][t] = pos
    for k,readings in by_frame.items():
        positions = {t:inches(p[k]) for t,p in grid.items() if k in p}
        total.update(score_frame(readings,positions))
    return total


def evaluate(args,q):
    base,before,after = [json.loads((d/f'{q}.json').read_text()) for d in
                         (args.base,args.original,args.revised)]
    for d in (before,after):
        if d['roster']!=base['roster'] or d['frames']!=base['frames']:
            raise ValueError('Mismatched map')
    check = compare_local(snapshot(before),snapshot(after))
    if any(n for key,n in check.items() if key!='same'):
        raise ValueError('Changed source boxes')
    cache = read_extra(args.corners/str(q))
    items = [json.loads(line) for line in (args.reads/f'{q}.jsonl').read_text().splitlines()]
    refs = references(base,cache,items)
    main = readable(base,load_features(args.features/str(q),args.main/str(q)))
    unique = {(k,t):pos for (k,t),pos in refs.items() if t not in main.get(k,{})}
    row = dict(qm=q,source_boxes=check['same'],queries=len(items),teams=len({t for k,t in refs}))
    for label,sample in [('all',refs),('corner_only',unique)]:
        first = assess(before,sample)
        last = assess(after,sample)
        row.update({label+'_reads':len(sample),label+'_wrong_before':first['wrong'],
                    label+'_wrong_after':last['wrong'],label+'_miss_before':first['missed'],
                    label+'_miss_after':last['missed']})
    return row


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('base','original','revised','corners','reads','features','main','out'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    with args.out.open('x') as f:
        for q in MATCHES:
            row = evaluate(args,q)
            if q==MATCHES[0]:
                writer = csv.DictWriter(f,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            print(row,flush=True)
