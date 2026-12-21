"""A small color and texture classifier for projected main-camera windows."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from math import dist
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from benchmark_crabbots import MATCHES
from compare_runs import compare_local,iou
from corner_digits import load_rows
from coverage_recovery import guard_for,samples,feasible
from evaluate_coverage_recovery import read_extra
from parallax_audit import pair_indices
from evaluate_parallax import marks,visible_hits
from evaluate_selective import snapshot
from guided_detection import missing
from terrain import inches,L,W,valid
from track_candidates import distinct,anchored


def load_all(args,q):
    data = json.loads((args.maps/f'{q}.json').read_text())
    rows = load_rows(args.direct,args.scales,args.lanes,q)
    for file in (args.boxes/f'{q}.json',args.maps/f'boxes_{q}.json'):
        for k,v in json.loads(file.read_text()).items():
            rows[int(k)].extend(v)
    if data['fps']!=5 or len(rows)!=815 or len(data['frames'])!=len(rows):
        raise ValueError('Expected a synchronized 815-frame replay')
    return data,rows


def patch_for(mat,x,y):
    """A 36-inch search window, projected at the local field scale."""
    a,b,c = mat @ (100*x/L,100*(y+15)/W,1.)
    u,v = a/c,b/c
    width = 36*mat[0,0]*100/L/c
    return round(u-width*.5),round(v-width*.92),round(u+width*.5),round(v)


def feature(img,bg,box,side):
    l,t,r,b = box
    if min(l,t,1920-r,720-b)<0 or min(r-l,b-t)<15:
        return None
    z = cv2.resize(img[t:b,l:r],(20,20),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    ref = cv2.resize(bg[t:b,l:r],(20,20),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    diff = np.abs(z-ref).max(2)
    gray = z.mean(2)
    color = z[:,:,0]-z[:,:,2]
    if side=='red':
        color = -color
    edge = np.abs(np.diff(gray,axis=1,append=gray[:,-1:]))+np.abs(np.diff(gray,axis=0,append=gray[-1:,:]))
    fg = np.stack([color,gray-gray.mean(),edge,np.maximum(color-.13,0),np.maximum(-color-.13,0),
                   diff,np.minimum(diff,.2),diff*color,edge*diff,diff*np.maximum(color-.1,0)],axis=2)
    return fg.reshape(5,4,5,4,10).mean((1,3)).ravel()


def train(X,Y):
    """Fit a regularized linear classifier using other matches only."""
    m = X.mean(0)
    std = X.std(0)+.01
    X = np.column_stack(((X-m)/std,np.ones(len(X))))
    def obj(w):
        logits = X@w
        loss = np.logaddexp(0,(1-2*Y)*logits).sum()+np.dot(w,w)
        return loss,X.T@(expit(logits)-Y)+2*w
    w = minimize(obj,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True,options=dict(maxiter=80)).x
    return lambda z:expit(((z-m)/std)@w[:-1]+w[-1])


def image(folder,k):
    img = cv2.imread(str(folder/f'f_{k:04}.jpg'))
    if img is None or img.shape!=(1080,1920,3):
        raise ValueError(f'Expected 1920 by 1080 frame at {folder}, index {k}')
    return img[:720]


def background(folder,guard):
    """Align eleven frames before taking a median to suppress moving objects."""
    inv = np.linalg.inv(guard.at(400))
    frames = [cv2.warpPerspective(image(folder,j),inv@guard.at(j),(1920,720))
              for j in range(15,815,75)]
    return np.median(np.stack(frames),axis=0).astype(np.uint8)


def targets(data,rows):
    grid = samples(data)
    for k,t,p,side in missing(data,rows):
        if grid[t][k].get('method')=='hidden_start':
            continue
        if any(dist(z['pos'],p)<24 for z in rows[k]):
            continue
        yield k,t,p,side


def training_windows(frame,rng):
    for z in frame:
        if not z['side'] or z['origin'].startswith('corner') or z['score']<.65:
            continue
        x,y = z['pos']
        side = z['side']
        yield x,y,side,1
        for u,v,s in [(x,y,'red' if side=='blue' else 'blue'),
                      (x+rng.uniform(-120,120),y+rng.uniform(-70,70),side),
                      (rng.uniform(0,L),rng.uniform(0,W),side)]:
            if not any(w['side'] in (None,s) and dist((u,v),w['pos'])<35 for w in frame):
                yield u,v,s,0


def collect(args,q):
    data,rows = load_all(args,q)
    guard = guard_for(data)
    rng = np.random.default_rng(q)
    jobs = defaultdict(list)
    tasks = list(targets(data,rows))
    for idx,(k,_,p,side) in enumerate(tasks):
        for delta in (0,200,-200):
            j = (k+delta)%len(rows)
            if delta and any(dist(z['pos'],p)<42 for z in rows[j]):
                continue
            jobs[j].append((idx,delta,p,side))
    X,Y,Z,indices = [],[],[],[]
    folder = args.matches/f'2026cagle_qm{q}'/'frames'
    reference = background(folder,guard)
    for k in range(len(rows)):
        if not jobs[k] and k%5:
            continue
        img = image(folder,k)
        mat = np.linalg.inv(guard.at(k))
        bg = cv2.warpPerspective(reference,mat@guard.at(400),(1920,720))
        if not k%5:
            for x,y,side,label in training_windows(rows[k],rng):
                ft = feature(img,bg,patch_for(mat,x,y),side)
                if ft is not None:
                    X.append(ft)
                    Y.append(label)
        for idx,delta,(x,y),side in jobs[k]:
            for dx in (-10,0,10):
                for dy in (-10,0,10):
                    ft = feature(img,bg,patch_for(mat,x+dx,y+dy),side)
                    if ft is not None:
                        Z.append(ft)
                        indices.append((idx,delta,dx,dy))
                        if delta and dx==0 and dy==0:
                            X.append(ft)
                            Y.append(0)
    return np.asarray(X),np.asarray(Y),np.asarray(Z),indices,tasks


def model_for(cache,q):
    X,Y = [np.concatenate([v[i] for j,v in cache.items() if j!=q]) for i in (0,1)]
    return train(X,Y)


def peaks(indices,scores):
    best = {}
    for (i,delta,dx,dy),s in zip(indices,scores,strict=True):
        key = i,delta
        if key not in best or best[key][0]<s:
            best[key] = float(s),dx,dy
    return best


def select(data,rows,tasks,best,delta,threshold,min_anchors):
    grid = samples(data)
    guard = guard_for(data)
    additions = defaultdict(list)
    for (i,shift),(score,dx,dy) in sorted(best.items(),key=lambda x:-x[1][0]):
        if shift!=delta or score<threshold:
            continue
        k,team,(x,y),side = tasks[i]
        pos = x+dx,y+dy
        box = patch_for(np.linalg.inv(guard.at(k)),*pos)
        frame = rows[k]+additions.get(k,[])
        if len(frame)>=6 or sum(z['side']==side for z in frame)>=3:
            continue
        if guard.reason(k,box) or not valid(pos):
            continue
        item = dict(box=box,pos=pos,side=side,origin='window',score=score,
                    guide_team=team,confirmed=False,read=None)
        if not distinct(item,frame):
            continue
        if any(k in h and dist(inches(h[k]),pos)<25 for u,h in grid.items() if u!=team):
            continue
        if sum(anchored(grid[team],rows,k,side,d) for d in (-1,1))<min_anchors:
            continue
        additions[k].append(item)
    return additions


def raw_boxes(data,vh,main):
    guard = guard_for(data)
    ox,oy = data['calibration']['crop'][:2]
    pool = defaultdict(list)
    for source,raw in [('vH2',vh),('parallax',main)]:
        if set(raw)!=set(range(len(data['frames']))):
            raise ValueError('Incomplete raw detector replay')
        for k,boxes in raw.items():
            links = pair_indices(boxes) if source=='parallax' else {}
            for i,(a,b,c,d,s,cls) in enumerate(boxes):
                if source=='vH2':
                    if cls not in (0,1):
                        continue
                    side = ('red','blue')[int(cls)]
                else:
                    if cls!=1:
                        continue
                    side = None
                    if i in links:
                        side = 'blue' if boxes[links[i]][5]==3 else 'red'
                box = [ox+a,oy+b,ox+c,oy+d]
                if min(c-a,d-b)<20 or c-a>205 or d-b>185 or guard.reason(k,box):
                    continue
                u,v = guard.floor(k,box)
                pos = u,v-15
                if dist(feasible(pos),pos)<=16:
                    pool[k].append(dict(origin=source,side=side,box=box,pos=pos,score=s,
                                        confirmed=False,read=None))
    return pool


def corroborate(rows,windows,pool,delta=0):
    """Require an actual robot box. Never export the proposed search window."""
    recovered = defaultdict(list)
    for k,items in windows.items():
        for window in items:
            side = window['side']
            frame = rows[k]+recovered.get(k,[])
            if len(frame)>=6 or sum(z['side']==side for z in frame)>=3:
                continue
            options = [r for r in pool.get((k+delta)%len(rows),[])
                       if r['side'] in (None,side) and iou(r['box'],window['box'])>=.30
                       and dist(r['pos'],window['pos'])<=20 and distinct(r,frame)]
            if not options:
                continue
            r = max(options,key=lambda z:iou(z['box'],window['box']))
            recovered[k].append(dict(r,side=side,detector_side=r['side'],
                                     window_score=window['score'],guide_team=window['guide_team']))
    return recovered


def evaluate(args,q,cache):
    data,rows = load_all(args,q)
    before = snapshot(data)
    X,Y,Z,indices,tasks = cache[q]
    predict = model_for(cache,q)
    scores = predict(X)
    best = peaks(indices,predict(Z))
    pool = raw_boxes(data,read_extra(args.vh/str(q)),read_extra(args.main/str(q)))
    result = dict(qm=q,queries=len(tasks),before=sum(map(len,rows)),
                  positives=int(sum(Y)),negatives=int(len(Y)-sum(Y)),
                  positive_hits=int(sum((scores>=args.threshold)&(Y==1))),
                  negative_hits=int(sum((scores>=args.threshold)&(Y==0))))
    for delta in (-200,200,0):
        windows = select(data,rows,tasks,best,delta,args.threshold,args.anchors)
        additions = corroborate(rows,windows,pool,delta)
        result[f'windows_{delta}'] = sum(map(len,windows.values()))
        result[f'queries_{delta}'] = sum(s==delta for i,s in best)
        result[f'hits_{delta}'] = sum(map(len,additions.values()))
    result['unknown_side'] = sum(r['detector_side'] is None for rs in additions.values() for r in rs)
    result.update(after=result['before']+result['hits_0'],marked=0,hits_before=0,hits_after=0,extra_marked=0)
    for k,points in marks(q):
        result['marked']+=len(points)
        result['hits_before']+=visible_hits(points,rows[k])
        result['hits_after']+=visible_hits(points,rows[k]+additions.get(k,[]))
        result['extra_marked']+=len(additions.get(k,[]))
    check = compare_local(before,snapshot(data))
    if any(n for key,n in check.items() if key!='same'):
        raise ValueError('Source observations changed')
    result['source_boxes'] = check['same']
    (args.out/f'{q}.json').write_text(json.dumps(additions))
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('matches','maps','direct','scales','lanes','boxes','vh','main','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--threshold',type=float,default=.8)
    p.add_argument('--anchors',choices=[0,1,2],type=int,default=0)
    args = p.parse_args()
    if not 0<args.threshold<1:
        p.error('Expected a threshold strictly between zero and one')
    args.out.mkdir()
    cv2.setNumThreads(1)
    cache = {}
    for q in MATCHES:
        start = perf_counter()
        cache[q] = collect(args,q)
        print('Windows',q,len(cache[q][-1]),round(perf_counter()-start,2),flush=True)
    with (args.out/'scores.csv').open('x') as f:
        for q in MATCHES:
            row = evaluate(args,q,cache)
            if q==MATCHES[0]:
                writer = csv.DictWriter(f,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            print(row,flush=True)
