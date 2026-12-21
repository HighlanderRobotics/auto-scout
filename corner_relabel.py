"""Test a second identity pass using calibrated corner observations."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from math import dist
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import compare_local
from corner_audit import assess, references
from coverage_recovery import samples
from evaluate_coverage_recovery import read_extra
from evaluate_selective import snapshot
from identity_benchmark import readable, crosscheck
from parallax_audit import load_features
from parallax_relabel import evidence, holdout, relabel
from terrain import inches


def merge(data, votes, refs):
    grid = samples(data)
    result = votes.copy()
    candidates = defaultdict(set)
    for (k,t),pos in refs.items():
        near = sorted((dist(pos,inches(g[k])),u) for u,g in grid.items() if k in g)
        if not near or near[0][0]>24 or (len(near)>1 and near[1][0]-near[0][0]<12):
            continue
        slot = near[0][1]
        if data['roster'].index(t)//3==data['roster'].index(slot)//3:
            candidates[k,slot].add(t)
    for key,teams in candidates.items():
        old,appearance = votes.get(key,(None,None))
        if old is None and len(teams)==1:
            result[key] = next(iter(teams)),appearance
    return result


def repair(data,votes,refs):
    combined = merge(data,votes,refs)
    keys = {key for key,value in combined.items() if value!=votes.get(key)}
    relabel(data,combined,corner=True,camera_keys=keys)


def evaluate(data,items,refs,seconds):
    main = readable(data,items)
    counts = defaultdict(Counter)
    def observe(revised,hidden):
        def score(label):
            counts['main_'+label].update(crosscheck(revised,main,hidden))
            counts['corner_'+label].update(assess(revised,{key:v for key,v in refs.items() if hidden(key[0])}))
        score('before')
        votes = evidence(revised,items,hidden)
        training = {key:v for key,v in refs.items() if not hidden(key[0])}
        repair(revised,votes,training)
        score('after')
    holdout(data,items,seconds=seconds,observe=observe,visual=True)
    return {f'{label}_{metric}':count[metric] for label,count in counts.items()
            for metric in ('visible','wrong','missed')}


def run(args,q):
    base,data = [json.loads((d/f'{q}.json').read_text()) for d in (args.base,args.maps)]
    if data['roster']!=base['roster'] or data['frames']!=base['frames']:
        raise ValueError('Mismatched match inputs')
    items = list(load_features(args.features/str(q),args.main/str(q)))
    reads = [json.loads(line) for line in (args.reads/f'{q}.jsonl').read_text().splitlines()]
    refs = references(base,read_extra(args.corners/str(q)),reads)
    for seconds in (1,5):
        yield dict(qm=q,seconds=seconds,**evaluate(data,items,refs,seconds))
    old = snapshot(data)
    relabel(data,evidence(data,items,visual=True),visual=True)
    repair(data,evidence(data,items),refs)
    check = compare_local(old,snapshot(data))
    if any(n for key,n in check.items() if key!='same'):
        raise ValueError('Changed source observations')
    print(q,check['same'],data['summary']['corner_relabel'],flush=True)
    (args.out/f'{q}.json').write_text(json.dumps(data))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('base','maps','corners','reads','features','main','out'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    args.out.mkdir()
    with (args.out/'scores.csv').open('x') as f:
        writer = None
        for q in MATCHES:
            for row in run(args,q):
                if writer is None:
                    writer = csv.DictWriter(f,row,lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(row,flush=True)
