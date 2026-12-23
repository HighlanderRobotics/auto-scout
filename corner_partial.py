"""Screen partial corner boxes without projecting a clipped bottom edge onto the floor."""
import argparse
from collections import defaultdict
import csv
import json
from math import dist
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import iou,compare_local
from corner_digits import queries,load_rows
from coverage_recovery import samples
from evaluate_coverage_recovery import read_extra
from evaluate_selective import snapshot
from terrain import L,inches


def depth(cam,p):
    return L-p[0] if cam else p[0]


def plausible(r):
    a,b,c,d = r['box']
    x,y,u,v = r['bumper']
    if r['score']<.45 or c-a<55 or y<244 or b<830:
        return False
    # Exclude bumpers covered by the center broadcast banner.
    if (x if r['cam'] else 960-u)<338 and v>292:
        return False
    return True


def exact(r):
    read = r['ocr']
    return read['team'] if read['team']==read['read'] and read['p']>=.98 else None


def recover(data,rows,items):
    grid = samples(data)
    pool = defaultdict(list)
    for r in items:
        if plausible(r):
            pool[r['k'],r['cam'],r['side']].append(r)
    result = defaultdict(list)
    for (k,cam,side),options in sorted(pool.items()):
        selected = rows[k]+result.get(k,[])
        if len(selected)>=6 or sum(z['side']==side for z in selected)>=3:
            continue
        teams = data['roster'][:3] if side=='blue' else data['roster'][3:]
        nearby = {t:inches(grid[t][k]) for t in teams if k in grid[t]
                  and depth(cam,inches(grid[t][k]))<230}
        isolated = len(nearby)==1 and not any(z['side'] in (None,side) and
                    depth(cam,z['pos'])<275 for z in selected)
        choices = []
        for r in options:
            team = exact(r)
            neighbors = [z for j in (k-1,k+1) for z in pool.get((j,cam,side),[])
                         if iou(r['box'],z['box'])>.4]
            if not neighbors:
                continue
            if not team and isolated:
                if r['box'][3]<1077 or r['box'][2]-r['box'][0]<75:
                    continue
                team = next(iter(nearby))
                if any(z['ocr']['team'] not in (None,team) and z['ocr']['p']>.80
                       for z in [r]+neighbors):
                    continue
            if team not in nearby or any(exact(z) not in (None,team) for z in neighbors):
                continue
            pos = nearby[team]
            if any(dist(z['pos'],pos)<40 or iou(r['box'],z['box'])>.2 for z in selected):
                continue
            if not isolated and not any(exact(z)==team for z in neighbors):
                continue
            if r['box'][3]>=1077 and pos[1]<135:
                continue
            choices.append(dict(box=r['box'],score=r['score'],side=side,pos=pos,
                                origin=f'corner{cam}_partial',read=exact(r),
                                position_source='map',confirmed=True))
        if len(choices)==1:
            result[k].append(choices[0])
    return dict(result)


def evaluate(args,q):
    data = json.loads((args.maps/f'{q}.json').read_text())
    rows = load_rows(args.direct,args.scales,args.lanes,q)
    cache = read_extra(args.corners/str(q))
    items = [json.loads(line) for line in (args.reads/f'{q}.jsonl').read_text().splitlines()]
    if [{k:v for k,v in r.items() if k!='ocr'} for r in items]!=list(queries(cache,rows)):
        raise ValueError('Partial or mismatched OCR cache')
    before = snapshot(data)
    added = recover(data,rows,items)
    check = compare_local(before,snapshot(data))
    if any(n for key,n in check.items() if key!='same'):
        raise ValueError('Source boxes changed')
    (args.out/f'{q}.json').write_text(json.dumps(added))
    n = sum(map(len,rows))
    def count(delta):
        return sum(map(len,recover(data,rows,[dict(r,k=(r['k']+delta)%len(rows))
                                               for r in items]).values()))
    return dict(qm=q,slots=len(rows)*6,source_boxes=check['same'],queries=len(items),
                before=n,after=n+sum(map(len,added.values())),
                exact=sum(bool(z['read']) for frame in added.values() for z in frame),
                early=count(-200),late=count(200))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('maps','direct','scales','lanes','corners','reads','out'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    with (args.out/'scores.csv').open('x') as f:
        for q in MATCHES:
            row = evaluate(args,q)
            if q==MATCHES[0]:
                writer = csv.DictWriter(f,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            print(row,flush=True)
