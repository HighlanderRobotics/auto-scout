"""Chronological identity benchmark, including disagreements added and removed."""
import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import compare_local
from evaluate_selective import snapshot
from parallax_audit import load_features
from parallax_relabel import check, evidence, holdout, relabel
from review_crossings import build


def evaluate(maps, features, detections, matches, out, q):
    original=json.loads((maps/f'{q}.json').read_text())
    data=deepcopy(original)
    items=list(load_features(features/str(q),detections/str(q)))
    held=holdout(data,items)
    assert held['old_conflicts']-held['fixed']+held['introduced']==held['new_conflicts']
    votes=evidence(data,items)
    relabel(data,votes)
    fitted=check(data,votes)
    assert held['checked']==fitted['checked']
    raw=compare_local(snapshot(original),snapshot(data))
    if any(n for key,n in raw.items() if key!='same'):
        raise ValueError('Changed original detections')
    windows=build(original,data,matches/f'2026cagle_qm{q}/frames',out/f'QM{q}.html')
    (out/f'{q}.json').write_text(json.dumps(data))
    return dict(qm=q,source_boxes=raw['same'],intervals=len(windows),
                relabeled=sum(data['summary']['parallax_relabel'].values()),
                checked=held['checked'],before=held['old_conflicts'],fixed=held['fixed'],
                introduced=held['introduced'],after=held['new_conflicts'],
                fitted_conflicts=fitted['new_conflicts'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('maps','features','detections','matches','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--only',nargs='+',type=int,default=MATCHES)
    args=p.parse_args()
    args.out.mkdir(parents=True)
    with (args.out/'scores.csv').open('x') as f:
        for index,q in enumerate(args.only):
            row=evaluate(args.maps,args.features,args.detections,args.matches,args.out,q)
            if index==0:
                writer=csv.DictWriter(f,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row,flush=True)
