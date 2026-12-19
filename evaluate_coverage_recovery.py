"""Match replay plus held-out box test. Never feed estimated paths into the truth set."""
from collections import Counter
from copy import deepcopy
from math import dist
from pathlib import Path
from time import perf_counter
import argparse
import json
import csv

from compare_runs import compare_local
from coverage_recovery import samples, observations, recover, apply
from edge_motion import edges
from evaluate_selective import snapshot
from terrain import inches, upgrade


def read_extra(folder):
    results = {}
    for path in sorted(folder.glob('[0-9]*.json')):
        results.update({int(k):v for k,v in json.loads(path.read_text()).items()})
    return results


def test(data,boxes):
    masked = deepcopy(data)
    truth = {}
    # Mask four 6 s windows for all teams simultaneously. Detector boxes
    # remain available, but names, terrain and older estimates inside are hidden.
    for track in masked['tracks']:
        keep = []
        for p in track['points']:
            if 15<=p['t']%40<21:
                if not p.get('estimated') and not p.get('bridged') and not str(p.get('source_id')).endswith(':None'):
                    truth[track['team'],round(p['t']*data['fps'])]=p
            else:
                keep.append(p)
        track['points']=keep
    result = samples(edges(recover(masked,boxes)))
    errors = [dist(inches(p),inches(result[team][k])) for (team,k),p in truth.items() if k in result[team]]
    return dict(masked=len(truth),restored=len(errors),within_1m=sum(e<=39.37 for e in errors),
                over_2m=sum(e>78.74 for e in errors),error_inches=round(sum(errors),2))


def run(path,args):
    source = json.loads(path.read_text())
    if len(source['frames'])!=815 or source['fps']!=5:
        return
    qm = int(path.parent.name.split('_')[1][2:])
    if args.matches and qm not in args.matches:
        return
    name = path.parent.name[:-4]
    ids = path.parent.with_name(name+'_ids')
    tracks = json.loads((ids/'tracklets.json').read_text())['frames']
    evidence = json.loads((ids/'evidence.json').read_text())
    dense = read_extra(args.dense/str(qm)) if args.dense else None
    if args.dense and set(dense)!=set(range(len(source['frames']))):
        raise ValueError(f'Incomplete second detector for {qm}')
    data = upgrade(source)
    if args.selective:
        data = json.loads((args.selective/f'{qm}.json').read_text())
    original = samples(data)
    reference = snapshot(data)
    start = perf_counter()
    boxes = list(observations(data,tracks,dense,evidence))
    out = apply(deepcopy(data),tracks,evidence,dense,boxes=boxes)
    result = samples(out)
    elapsed = perf_counter()-start
    comparison = compare_local(reference,snapshot(out))
    assert not sum(n for k,n in comparison.items() if k!='same')
    for team,pts in original.items():
        for k,p in pts.items():
            assert k in result[team]
            if not p.get('estimated'):
                assert p==result[team][k]
    counts = Counter(p.get('method','named') for v in result.values() for p in v.values())
    row = dict(qm=qm,slots=4890,before=sum(map(len,original.values())),after=sum(counts.values()),
               named=counts['named'],added_box_estimates=counts['detector_track'],
               new_motion=counts['terrain_recovery'],stationary=counts['stationary_gap'],edge=counts['edge_still']+counts['edge_motion'],unchanged_boxes=comparison['same'],
               seconds=round(elapsed,3))
    if args.save:
        (args.out/f'{qm}.json').write_text(json.dumps(out))
    row.update(test(data,boxes))
    return row


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--dense',type=Path)
    p.add_argument('--selective',type=Path)
    p.add_argument('--matches',type=int,nargs='+')
    p.add_argument('--save',action='store_true')
    args = p.parse_args()
    args.out.mkdir(parents=True)
    total = Counter()
    with (args.out/'scores.csv').open('x') as report:
        for path in sorted(args.root.glob('2026cagle_qm*_map/paths.json')):
            row = run(path,args)
            if not row:
                continue
            if not total:
                writer = csv.DictWriter(report,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            report.flush()
            total.update(row)
            print(row['qm'],row['before'],row['after'],row['restored'],row['within_1m'],flush=True)
    print(total)
