"""Matched-frame proxy metrics. Saved tracks are not independent labels."""
import argparse
from math import dist
from scipy.optimize import linear_sum_assignment
import csv
import json
from pathlib import Path

from auto_paths import field_position, load_calibration
from benchmark_crabbots import MATCHES
from evaluate_detector import count_matches
from compare_runs import iou
from field_guard import FieldGuard


def select(boxes,crop,guard,k,crab,threshold=.3):
    result = []
    a,b = crop[:2]
    for x,y,u,v,s,cls in sorted(boxes,key=lambda r:-r[4]):
        if s<threshold or (crab and cls not in (0,1)):
            continue
        box = [a+x,b+y,a+u,b+v]
        if guard.reason(k,box) or field_position(box,guard.at(k)) is None:
            continue
        if not any(iou(box,r['box'])>.5 for r in result):
            result.append(dict(box=box,class_id=0,score=s,side=int(cls) if crab else None))
    return result


def fuse(left,right):
    """Greedy one-to-one weighted box fusion. Suppress duplicate colors."""
    result = []
    remaining = list(right)
    for a in left:
        b = max(remaining,key=lambda r:iou(a['box'],r['box']),default=None)
        if b and iou(a['box'],b['box'])>=.4:
            remaining.remove(b)
            p,q = a['score'],b['score']
            result.append(dict(a if p>=q else b,box=[(p*x+q*y)/(p+q) for x,y in zip(a['box'],b['box'])]))
        else:
            result.append(a)
    return sorted(result+remaining,key=lambda r:-r['score'])


def capped(rows):
    if not rows or rows[0]['side'] is None:
        return rows[:6]
    return [r for side in (0,1) for r in [b for b in rows if b['side']==side][:3]]


def rescue(local,extra):
    # Keep the original high-confidence boxes. Reject nearby duplicates
    # even if the two models cropped the chassis at different heights.
    def center(r):
        a,b,c,d = r['box']
        return (a+c)/2,(b+d)/2
    result = list(local[:6])
    for box in extra:
        if len(result)>=6:
            break
        if all(iou(box['box'],r['box'])<.3 and dist(center(box),center(r))>44 for r in result):
            result.append(dict(box,side=None))
    return result


def visible_hits(points,rows):
    # Manual centers use half-resolution pixels and a fixed 280px top crop.
    if not rows or not points:
        return 0
    centers = [((a+c)/4,(b+d)/4-140) for a,b,c,d in (r['box'] for r in rows)]
    cost = [[int(dist(p,c)>22) for c in centers] for p in points]
    ii,jj = linear_sum_assignment(cost)
    return sum(int(cost[i][j]==0) for i,j in zip(ii,jj))


def score(root,folder,q):
    key = f'2026cagle_qm{q}_retry2'
    data = json.loads((root/f'runs/{key}_map/paths.json').read_text())
    guard = FieldGuard(*load_calibration(root/f'matches/{key}/calibration.json'),5)
    runs = {p.stem.split('_',1)[1]:json.loads(p.read_text()) for p in folder.glob(f'{q}_*.json')}
    if len(runs)!=4:
        return []
    ids = runs['local_960']['frames']
    assert all(r['frames']==ids for r in runs.values())
    outputs = {}
    for tag,r in runs.items():
        outputs[tag] = ([select(rows,r['crop'],guard,k,tag!='local_960') for k,rows in zip(ids,r['boxes'])],r['seconds'])
    a,ta = outputs['vA0_1280']
    b,tb = outputs['vH2_1280']
    outputs['fusion'] = ([fuse(x,y) for x,y in zip(a,b)],ta+tb)
    local,tl = outputs['local_960']
    for key,source in [('A','vA0_1280'),('H','vH2_1280')]:
        rows,elapsed = outputs[source]
        fraction = sum(len(r)<6 for r in local)/len(local)
        outputs['rescue_'+key] = ([rescue(x,y) for x,y in zip(local,rows)],tl+fraction*elapsed)
    for name in ('local_960','vH2_1280'):
        r = runs[name]
        outputs[name+'_low'] = ([select(rows,r['crop'],guard,k,name!='local_960',.1)
                                  for k,rows in zip(ids,r['boxes'])],r['seconds'])
    manual = json.loads((Path(__file__).parent/'results/glendale_visible_centers.json').read_text())[str(q)]
    labeled = {ids[j]:centers for j,centers in zip((3,18,35),manual)}
    stats = []
    for tag,(detections,elapsed) in outputs.items():
        requested = visible = found = reviewed = 0
        slots = refs = hits = full = over = 0
        for k,rows in zip(ids,detections):
            ref = [dict(box=r['box'],class_id=0) for r in data['frames'][k]['robots']
                   if r['field'] and not r['id'].startswith('u') and not r['id'].endswith(':None')]
            chosen = capped(rows)
            if k in labeled:
                visible += len(labeled[k])
                found += visible_hits(labeled[k],chosen)
                reviewed += len(chosen)
            requested += len(outputs['local_960'][0][ids.index(k)])<6
            slots += len(chosen)
            full += len(chosen)==6
            over += len(rows)-len(chosen)
            refs += len(ref)
            hits += count_matches(chosen,ref,.5)['true_positive']
        stats.append(dict(qm=q,model=tag,frames=len(ids),slots=slots,all_six=full,excess=over,
                          references=refs,matched=hits,visible=visible,found=found,reviewed=reviewed,requests=requested,seconds=round(elapsed,4)))
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('folder',type=Path)
    args = parser.parse_args()
    rows = [r for q in MATCHES for r in score(args.root,args.folder,q)]
    if not rows:
        return
    for model in sorted({r['model'] for r in rows}):
        def total(k):
            return sum(r[k] for r in rows if r['model']==model)
        n = total('frames')
        print(model,n,round(100*total('slots')/(6*n),2),round(100*total('all_six')/n,2),
              round(100*total('matched')/total('references'),2),round(825*total('seconds')/n,1),total('excess'),total('found'),total('visible'),total('reviewed'))
    if len(rows)==len(MATCHES)*9:
        with (args.folder/'summary.csv').open('w') as f:
            w = csv.DictWriter(f,rows[0],lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


if __name__=='__main__':
    main()
