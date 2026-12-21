"""Validate far-lane camera sightings against synchronous robot and bumper boxes."""
import argparse
import csv
import json
from math import dist
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import iou, compare_local
from evaluate_selective import snapshot
from coverage_recovery import samples
from evaluate_coverage_recovery import read_extra
from evaluate_parallax import marks, visible_hits
from parallax_audit import pair_indices
from terrain import inches


def stripe_at(points,k):
    p = points.get(k,{})
    if p.get('method')=='lane_camera':
        return p['stripe_uv_score'][:2]
    if p.get('method')!='lane_motion':
        return None
    a,b = (points.get(j,{}) for j in (k-1,k+1))
    if a.get('method')==b.get('method')=='lane_camera':
        left,right = a['stripe_uv_score'][:2],b['stripe_uv_score'][:2]
        if dist(left,right)<=28:
            return [(x+y)/2 for x,y in zip(left,right)]


def locate(boxes,cam,uv):
    u,v = uv
    if cam:
        u = 960-u
    found = []
    for i,j in pair_indices(boxes).items():
        a,b,c,d,s,_ = boxes[i]
        x,y,w,h,f,cls = boxes[j]
        if cls!=3+cam or min(s,f)<.35 or c-a<42 or a<4 or c>956 or d>358:
            continue
        if abs((x+w)/2-u)>30 or abs((y+h)/2-v)>9:
            continue
        found.append(([960*cam+a,720+b,960*cam+c,720+d],s))
    if len(found)==1:
        return found[0]


def recover(data,rows,cache):
    if data['fps']!=5 or set(cache)!=set(range(len(rows))) or len(rows)!=len(data['frames']):
        raise ValueError('Expected synchronous views at 5 Hz')
    if any(abs(f['t']-k/5)>.001 or len(cache[k])!=2 for k,f in enumerate(data['frames'])):
        raise ValueError('Misaligned timestamps or missing view')
    result = [list(r) for r in rows]
    grid = samples(data)
    for idx,t in enumerate(data['roster']):
        cam = idx//3
        side = ('blue','red')[cam]
        points = grid[t]
        hits = {}
        for k,p in points.items():
            uv = stripe_at(points,k)
            if uv is None:
                continue
            hit = locate(cache[k][cam],cam,uv)
            if hit:
                hits[k] = hit
        for k,(box,s) in hits.items():
            selected = result[k]
            if len(selected)>=6 or sum(z['side']==side for z in selected)>=3:
                continue
            if not any(j in hits and iou(hits[j][0],box)>.45 for j in (k-1,k+1)):
                continue
            pos = inches(points[k])
            if any(dist(z['pos'],pos)<40 or iou(z['box'],box)>.25 for z in selected):
                continue
            selected.append(dict(origin=f'corner{cam}_lane',pos=pos,box=box,side=side,
                                 score=s,confirmed=True,read=None))
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('maps','direct','scales','corners','out'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    with (args.out/'scores.csv').open('x') as f:
        for q in MATCHES:
            data,rows,scales = [json.loads((folder/f'{q}.json').read_text())
                                for folder in (args.maps,args.direct,args.scales)]
            for k,extra in scales.items():
                rows[int(k)].extend(extra)
            before = snapshot(data)
            cache = read_extra(args.corners/str(q))
            result = recover(data,rows,cache)
            check = compare_local(before,snapshot(data))
            if any(n for key,n in check.items() if key!='same'):
                raise ValueError('Source boxes changed')
            controls = []
            for delta in (-200,200):
                shifted = {k:cache[(k+delta)%len(cache)] for k in cache}
                trial = recover(data,rows,shifted)
                controls.append(sum(len(r)-len(rows[k]) for k,r in enumerate(trial)))

            added = {k:r[len(rows[k]):] for k,r in enumerate(result) if len(r)>len(rows[k])}
            (args.out/f'{q}.json').write_text(json.dumps(added))
            score = dict(qm=q,slots=6*len(rows),source_boxes=check['same'],
                         early_control=controls[0],late_control=controls[1],before=sum(map(len,rows)),after=sum(map(len,result)),
                         marked=0,hits=0,new_marked_boxes=0)
            for k,points in marks(q):
                score['marked']+=len(points)
                score['hits']+=visible_hits(points,result[k])
                score['new_marked_boxes']+=len(added.get(k,[]))
            if q==MATCHES[0]:
                writer = csv.DictWriter(f,score,lineterminator='\n')
                writer.writeheader()
            writer.writerow(score)
            print(score,flush=True)
