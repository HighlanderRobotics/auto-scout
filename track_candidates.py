"""Test unused current-frame detector boxes against gaps on supported tracks."""
import argparse
from collections import defaultdict, Counter
import csv
import json
from math import dist
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import compare_local, iou
from corner_digits import load_rows
from coverage_recovery import feasible, guard_for, samples
from evaluate_coverage_recovery import read_extra
from evaluate_parallax import marks, visible_hits
from evaluate_selective import snapshot
from guided_detection import missing
from parallax_audit import pair_indices
from parallax_fusion import camera_rows, project, validate
from terrain import L, inches


def distinct(row,frame):
    return all(dist(row['pos'],z['pos'])>=30 and iou(row['box'],z['box'])<=.30 for z in frame)


def proposals(data,base,rows,vh,main,corners):
    if (data['frames']!=base['frames'] or data['roster']!=base['roster'] or data['fps']!=5
            or len(data['frames'])!=len(rows)
            or any(set(cache)!=set(range(len(rows))) for cache in (vh,main,corners))):
        raise ValueError('Unsynchronized detector inputs')
    guard = guard_for(data)
    x,y = data['calibration']['crop'][:2]
    pool = defaultdict(list)

    def offer(k,name,side,box,pos,score):
        r = dict(origin=name,side=side,box=box,pos=pos,score=score,confirmed=False,read=None)
        if dist(pos,feasible(pos))<=14 and distinct(r,rows[k]):
            pool[k].append(r)

    for name,cache in [('vH2',vh),('parallax',main)]:
        for k,boxes in cache.items():
            links = pair_indices(boxes) if name=='parallax' else {}
            for i,(a,b,c,d,s,cls) in enumerate(boxes):
                if name=='vH2':
                    if cls not in (0,1):
                        continue
                    side = ('red','blue')[int(cls)]
                else:
                    if cls!=1 or i not in links:
                        continue
                    side = 'blue' if boxes[links[i]][5]==3 else 'red'
                box = [x+a,y+b,x+c,y+d]
                if s<.1 or min(c-a,d-b)<20 or c-a>205 or d-b>185 or guard.reason(k,box):
                    continue
                u,v = guard.floor(k,box)
                offer(k,name,side,box,(u,v-15),s)
    for cam in (0,1):
        mat,_ = validate(base,list(camera_rows(corners,cam)),cam)
        if mat is None:
            continue
        for k,views in corners.items():
            boxes = views[cam]
            for i,j in pair_indices(boxes).items():
                a,b,c,d,s,_ = boxes[i]
                l,h,r,v,f,cls = boxes[j]
                if min(s,f)<.25 or c-a<35 or b<85 or d>358 or min(a,960-c)<4:
                    continue
                u = (l+r)/2
                p = project((960-u if cam else u,v),mat)
                if p is None:
                    continue
                pos = (L-p[0] if cam else p[0],p[1])
                box = [960*cam+a,720+b,960*cam+c,720+d]
                offer(k,'corner'+str(cam),'blue' if cls==3 else 'red',box,pos,s)
    return pool


def anchored(points,rows,k,side,direction):
    for j in range(k+direction,k+6*direction,direction):
        if j not in points:
            return False
        p = inches(points[j])
        if any(z['side']==side and dist(z['pos'],p)<15 and z['score']>.4 for z in rows[j]):
            return True
    return False


def recover(data,rows,pool,shift=0):
    grid = samples(data)
    added = defaultdict(list)
    for k,t,p,side in missing(data,rows):
        if grid[t][k].get('method')=='hidden_start':
            continue
        if not all(anchored(grid[t],rows,k,side,d) for d in (-1,1)):
            continue
        frame = rows[k]+added.get(k,[])
        if len(frame)>=6 or sum(z['side']==side for z in frame)>=3:
            continue
        for r in sorted(pool.get((k+shift)%len(rows),[]),key=lambda z:-z['score']):
            if r['side']!=side or dist(p,r['pos'])>16 or not distinct(r,frame):
                continue
            if any(k in pts and dist(r['pos'],inches(pts[k]))<23 for u,pts in grid.items() if t!=u):
                continue
            added[k].append(dict(r,temporal_support=True,guide_team=t))
            break
    return added


def evaluate(args,q):
    data,base = [json.loads((d/f'{q}.json').read_text()) for d in (args.maps,args.base)]
    before = snapshot(data)
    rows = load_rows(args.direct,args.scales,args.lanes,q)
    pool = proposals(data,base,rows,*(read_extra(d/str(q)) for d in (args.vh,args.main,args.corners)))
    added = recover(data,rows,pool)
    counts = Counter(r['origin'] for group in added.values() for r in group)
    score = dict(qm=q,before=sum(map(len,rows)),vh=counts['vH2'],main=counts['parallax'],
                 corner=counts['corner0']+counts['corner1'])
    score['after'] = score['before']+sum(counts.values())
    for shift in (-200,200,-81,81):
        control = recover(data,rows,pool,shift)
        score[f'shift_{shift}'] = sum(map(len,control.values()))
    score.update(marked=0,hits_before=0,hits_after=0)
    for k,points in marks(q):
        score['marked']+=len(points)
        score['hits_before']+=visible_hits(points,rows[k])
        score['hits_after']+=visible_hits(points,rows[k]+added.get(k,[]))
    check = compare_local(before,snapshot(data))
    if any(n for key,n in check.items() if key!='same'):
        raise ValueError('Source boxes changed')
    score['source_boxes'] = check['same']
    (args.out/f'{q}.json').write_text(json.dumps(added))
    return score


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('maps','base','direct','scales','lanes','vh','main','corners','out'):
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
