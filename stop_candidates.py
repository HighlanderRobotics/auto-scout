"""Require synchronized robot boxes and a matching foreground band during a stop."""
import argparse
from collections import defaultdict
import csv
import json
from math import dist
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import compare_local,iou
from coverage_recovery import samples
from evaluate_coverage_recovery import read_extra
from evaluate_parallax import marks,visible_hits
from evaluate_selective import snapshot
from window_detector import raw_boxes,distinct,load_all
from terrain import inches


def recover(data,rows,pool,shift=0):
    n = len(rows)
    grid = samples(data)
    result = defaultdict(list)
    for i,t in enumerate(data['roster']):
        side = ('blue','red')[i//3]
        for k,p in grid.get(t, {}).items():
            if p.get('method')!='stop_template' or not p.get('matching_bands'):
                continue
            frame = rows[k]+result.get(k,[])
            if len(frame)>=6 or sum(r['side']==side for r in frame)>=3:
                continue
            j = (k+shift)%n
            options = []
            for r in pool.get(j,()):
                if r['side']!=side or r['score']<.10 or dist(inches(p),r['pos'])>24:
                    continue
                if not distinct(r,frame) or any(u!=t and k in pts and dist(inches(pts[k]),r['pos'])<26
                                               for u,pts in grid.items()):
                    continue
                if not any(s['side']==side and iou(r['box'],s['box'])>=.5
                           for f in (j-1,j+1) for s in pool.get(f,())):
                    continue
                options.append(r)
            if len(options)==1:
                result[k].append(dict(options[0],guide_team=t,matching_bands=p['matching_bands']))
    return result


def evaluate(args,q):
    data,rows = load_all(args,q)
    source = snapshot(data)
    stop = args.stops/f'{q}.json'
    if stop.exists():
        data = json.loads(stop.read_text())
    check = compare_local(source,snapshot(data))
    if any(n for key,n in check.items() if key!='same'):
        raise ValueError('Original detections changed')
    pool = raw_boxes(data,read_extra(args.vh/str(q)),read_extra(args.main/str(q))) if stop.exists() else {}
    added = recover(data,rows,pool)
    count = sum(map(len,added.values()))
    row = dict(qm=q,source_boxes=check['same'],before=sum(map(len,rows)),added=count,
               after=sum(map(len,rows))+count,marked=0,hits_before=0,hits_after=0,added_marked=0)
    for k,points in marks(q):
        row['marked']+=len(points)
        row['hits_before']+=visible_hits(points,rows[k])
        row['hits_after']+=visible_hits(points,rows[k]+added.get(k,[]))
        row['added_marked']+=len(added.get(k,[]))
    for shift in (-350,-200,200,350):
        row[f'shift_{shift}'] = sum(map(len,recover(data,rows,pool,shift).values()))
    if added:
        (args.out/f'{q}.json').write_text(json.dumps(added))
    return row


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('maps','direct','scales','lanes','boxes','stops','vh','main','out'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    with (args.out/'scores.csv').open('x') as f:
        for q in MATCHES:
            row = evaluate(args,q)
            if q==MATCHES[0]:
                writer = csv.DictWriter(f,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            print(row,flush=True)
