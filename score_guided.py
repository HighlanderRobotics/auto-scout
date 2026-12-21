"""Count only current-frame, distinct robot boxes after position-guided inference."""
import argparse
import csv
import json
from math import dist
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import iou
from coverage_recovery import guard_for,feasible
from evaluate_parallax import marks,visible_hits
from guided_detection import queries
from evaluate_coverage_recovery import read_extra


def distinct(box,pos,selected):
    for z in selected:
        if dist(pos,z['pos'])<30:
            return False
        if not z['origin'].startswith('corner') and iou(box,z['box'])>.32:
            return False
    return True


def cross_scale(query,boxes,full,crop):
    """Require matching class and overlap in both resolutions at the same time."""
    x,y=query['left'],query['top']
    x0,y0=crop[:2]
    for a,b,c,d,s,cls in boxes:
        if cls!=int(query['side']=='blue') or min(a,b,384-c,256-d)<2:
            continue
        box=[x+a,y+b,x+c,y+d]
        for u,v,w,h,conf,label in full:
            if label!=cls or min(conf,s)<.1 or max(conf,s)<.2:
                continue
            if iou(box,[x0+u,y0+v,x0+w,y0+h])>=.55:
                yield (a,b,c,d,s,cls)
                break


def recover(data,rows,outputs,full=None):
    if [r['query'] for r in outputs]!=list(queries(data,rows)):
        raise ValueError('Different crop queries or partial replay')
    guard = guard_for(data)
    result = [list(r) for r in rows]
    options = []
    for r in outputs:
        q = r['query']
        x,y,k,side = q['left'],q['top'],q['k'],q['side']
        choices=[b for b in r['boxes'] if b[4]>=.3]
        if full is not None:
            choices.extend(cross_scale(q,[b for b in r['boxes'] if b[4]<.3],full[k],
                                       data['calibration']['crop']))
        for a,b,c,d,s,cls in choices:
            if cls!=int(side=='blue') or min(a,b,384-c,256-d)<2:
                continue
            if min(c-a,d-b)<20 or c-a>205 or d-b>185:
                continue
            box = [a+x,b+y,c+x,d+y]
            if guard.reason(k,box):
                continue
            u,v = guard.floor(k,box)
            pos = (u,v-15)
            error = dist(pos,q['pos'])
            if error>22 or dist(feasible(pos),pos)>18:
                continue
            options.append((s-.01*error,k,q['team'],dict(box=box,side=side,pos=pos,
                            origin='guided',score=s,read=None,confirmed=False)))
    used = set()
    for _,k,team,r in sorted(options,key=lambda item:-item[0]):
        frame = result[k]
        if (k,team) in used or len(frame)>=6 or sum(z['side']==r['side'] for z in frame)>=3:
            continue
        if distinct(r['box'],r['pos'],frame):
            frame.append(r)
            used.add((k,team))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('maps','direct','inference','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--full',type=Path)
    parser.add_argument('--matches',type=int,nargs='+',default=MATCHES)
    args=parser.parse_args()
    args.out.mkdir(parents=True)
    with (args.out/'summary.csv').open('x') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['qm','slots','before','queries','after','marked','hits','new_marked_boxes'])
        for q in args.matches:
            data,rows,outputs=[json.loads((folder/f'{q}.json').read_text()) for folder
                               in (args.maps,args.direct,args.inference)]
            new=recover(data,rows,outputs,read_extra(args.full/str(q)) if args.full else None)
            added={k:r[len(rows[k]):] for k,r in enumerate(new) if len(r)>len(rows[k])}
            (args.out/f'{q}.json').write_text(json.dumps(added))
            marked,hits,delta=0,0,0
            for k,centers in marks(q):
                marked+=len(centers)
                hits+=visible_hits(centers,[r for r in new[k] if not r['origin'].startswith('corner')])
                delta+=len(added.get(k,[]))
            row=[q,len(rows)*6,sum(map(len,rows)),len(outputs),sum(map(len,new)),marked,hits,delta]
            print(row,flush=True)
            writer.writerow(row)
