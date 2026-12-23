"""Recover short interior gaps from a continuous, partially visible bumper."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from math import dist
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import compare_local,iou
from corner_digits import load_rows
from corner_track import route
from coverage_recovery import samples
from evaluate_coverage_recovery import read_extra
from evaluate_selective import snapshot
from parallax_audit import pair_indices
from parallax_fusion import validate,camera_rows,project
from terrain import L,W,inches,valid


def candidates(base,cache,reads):
    numbers = {(r['k'],tuple(r['box'])):r['ocr'] for r in reads}
    pool = defaultdict(list)
    for cam in (0,1):
        mat,_ = validate(base,list(camera_rows(cache,cam)),cam)
        if mat is None:
            continue
        for k,views in cache.items():
            boxes = views[cam]
            for i,j in pair_indices(boxes).items():
                a,b,c,d,s,_ = boxes[i]
                x,y,u,v,f,cls = boxes[j]
                if (cls!=3+cam or min(s,f)<.45 or min(a,960-c)<5 or b<110
                        or c-a<24 or u-x<18 or not 210<v<350 or d>358):
                    continue
                center = (x+u)/2
                p = project((960-center if cam else center,v),mat)
                if p is None or p[0]>210 or p[1]>105:
                    continue
                pos = L-p[0] if cam else p[0],p[1]
                if not valid(pos):
                    continue
                box = [960*cam+a,720+b,960*cam+c,720+d]
                pool[k,cam].append((pos,box,numbers.get((k,tuple(box))),s))
    return pool


def supported(hits,team):
    exact,similar = set(),set()
    for k,(_,_,r,_) in hits.items():
        if not r or r['p']<.98:
            continue
        if r['team'] and r['team']==r['read'] and r['team']!=team:
            return False
        if r['team']!=team or len(r['read'] or '')!=len(team):
            continue
        if r['read']==team:
            exact.add(k)
        if sum(x!=y for x,y in zip(r['read'],team))<=1:
            similar.add(k)
    return bool(exact) and any(0<abs(a-b)<=5 for a in exact for b in similar)


def bridge(a,b,left,right,hits,occupied):
    if len(hits)<.65*(b-a-1) or len(hits)<5:
        return {}
    keys = sorted(hits)
    for i,j in zip(keys,keys[1:]):
        if j-i>4 or dist(hits[i][0],hits[j][0])>25*(j-i):
            return {}
        if j==i+1 and iou(hits[i][1],hits[j][1])<.15:
            return {}
    # Hand-off between projections can exceed the speed limit. Drop at most
    # two edge anchors per end and check the resulting path against every box.
    anchors = {a:left,b:right}
    for k,(p,*_) in hits.items():
        if dist(p,left)>30*(k-a) or dist(p,right)>30*(b-k):
            if min(k-a,b-k)>2:
                return {}
            continue
        anchors[k] = p
    if len(anchors)<7:
        return {}
    path = route(anchors,occupied,handoff={k:h[0] for k,h in hits.items() if k not in anchors})
    if not path or any(dist(path[k],hit[0])>1/.0254 for k,hit in hits.items()):
        return {}
    return path


def search(data,pool,shift=0,mask=0):
    grid = samples(data)
    n = len(data['frames'])
    for i,t in enumerate(data['roster']):
        cam = i//3
        pts = grid[t]
        keys = sorted(pts)
        windows = zip(keys,keys[1:])
        if mask:
            # Only the two endpoints and other robots are visible to the solver.
            windows = ((a,a+mask+1) for a in range(0,n-mask-1,mask+1)
                       if a in pts and a+mask+1 in pts)
        for a,b in windows:
            if not 6<=b-a<=60:
                continue
            left,right = inches(pts[a]),inches(pts[b])
            if any((L-x if cam else x)>240 or y>110 for x,y in (left,right)):
                continue
            occupied = {k:[inches(g[k]) for u,g in grid.items() if u!=t and k in g]
                        for k in range(a+1,b)}
            hits = {}
            for k,others in occupied.items():
                options = [row for row in pool.get(((k+shift)%n,cam),[])
                           if all(dist(row[0],p)>=30 for p in others)]
                if len(options)>1:
                    break
                if options:
                    hits[k] = options[0]
            else:
                if supported(hits,t):
                    path = bridge(a,b,left,right,hits,occupied)
                    if path:
                        yield t,cam,hits,path


def replay(data,pool,rows):
    from track_candidates import distinct
    grid = samples(data)
    added = defaultdict(list)
    proposals = list(search(data,pool))
    counts = Counter()
    for t,cam,hits,path in proposals:
        if any(other!=t and any(dist(path[k],route2[k])<24 for k in path.keys()&route2.keys())
               for other,_,_,route2 in proposals):
            continue
        track = next(tr for tr in data['tracks'] if tr['team']==t)
        for k,(x,y) in path.items():
            method = 'narrow_motion'
            point = dict(t=data['frames'][k]['t'],x=x*100/L,y=y*100/W,estimated=True)
            if k in hits:
                pos,box,r,score = hits[k]
                method = 'narrow_camera'
                number = r['read'] if r and r['read']==r['team']==t and r['p']>=.98 else None
                point.update(box=box,measurement_inches=pos,number=number,source_id=f'corner{cam}')
                frame = rows[k]+added.get(k,[])
                side = ('blue','red')[cam]
                row = dict(origin=f'corner{cam}_narrow',side=side,box=box,pos=pos,score=score,
                           confirmed=False,read=number,guide_team=t)
                if (len(frame)<6 and sum(z['side']==side for z in frame)<3 and distinct(row,frame)
                        and any(j in hits and iou(hits[j][1],box)>=.35 for j in (k-1,k+1))):
                    added[k].append(row)
            point['method'] = method
            counts[method]+=1
            track['points'].append(point)
        track['points'].sort(key=lambda p:p['t'])
    if counts:
        summary = data['summary']
        summary['estimated_path_points'] = sum(bool(p.get('estimated'))
            for track in data['tracks'] for p in track['points'])
        methods = Counter(p.get('method','named') for pts in samples(data).values() for p in pts.values())
        summary['coverage_pass'].update(after=sum(methods.values()),methods=dict(methods))
    return counts,added


def test_masks(data,pool,mask):
    from contact_mask import observed
    grid = samples(data)
    errors = []
    tracks = 0
    for team,_,_,path in search(data,pool,mask=mask):
        ref = grid[team]
        sample = [dist(p,inches(ref[k])) for k,p in path.items() if observed(ref.get(k))]
        if sample:
            tracks+=1
            errors.extend(sample)
    return {f'mask{mask}_paths':tracks,f'mask{mask}_tested':len(errors),
            f'mask{mask}_within':sum(e<=1/.0254 for e in errors),
            f'mask{mask}_sum_milli_in':round(sum(errors)*1000)}


def evaluate(args,q):
    data,base = [json.loads((folder/f'{q}.json').read_text()) for folder in (args.maps,args.base)]
    cache = read_extra(args.corners/str(q))
    if (data['roster']!=base['roster'] or data['frames']!=base['frames'] or data['fps']!=5
            or set(cache)!=set(range(len(data['frames'])))):
        raise ValueError('Unsynchronized corner inputs')
    reads = [json.loads(line) for line in (args.reads/f'{q}.jsonl').read_text().splitlines()]
    from corner_digits import registered_queries
    if [{k:v for k,v in row.items() if k!='ocr'} for row in reads]!=list(registered_queries(base,cache)):
        raise ValueError('Mismatched reader cache')
    old = samples(data)
    before = snapshot(data)
    rows = load_rows(args.direct,args.scales,args.lanes,q)
    for k,extra in json.loads((args.boxes/f'{q}.json').read_text()).items():
        rows[int(k)].extend(extra)
    pool = candidates(base,cache,reads)
    row = dict(qm=q,map_before=sum(map(len,old.values())),direct_before=sum(map(len,rows)))
    for shift in (-200,200,-81,81):
        row[f'shift_{shift}'] = sum(len(path) for _,_,_,path in search(data,pool,shift))
    for length in (10,34):
        row.update(test_masks(data,pool,length))
    counts,added = replay(data,pool,rows)
    check = compare_local(before,snapshot(data))
    new = samples(data)
    if any(n for key,n in check.items() if key!='same') or any(
            new[t][k]!=v for t,ps in old.items() for k,v in ps.items()):
        raise ValueError('Changed existing observations')
    row.update(source_boxes=check['same'],camera=counts['narrow_camera'],motion=counts['narrow_motion'],
               map_after=sum(map(len,new.values())),direct_after=row['direct_before']+sum(map(len,added.values())))
    (args.out/f'{q}.json').write_text(json.dumps(data))
    (args.out/f'boxes_{q}.json').write_text(json.dumps(added))
    return row


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('maps','base','corners','reads','direct','scales','lanes','boxes','out'):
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
