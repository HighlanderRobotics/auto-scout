"""Local Glendale secondary-camera experiment. No calibration is reused between matches."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter
import cv2

from benchmark_crabbots import MATCHES
from consistent_ids import bumper_alliance
from coverage_recovery import observations,recover,samples
from edge_motion import edges
from lower_views import supplement
from evaluate_coverage_recovery import read_extra
from coverage_recovery import track_votes
from missing_identity import resolve
from selective_recovery import read_history
import numpy as np


def detect(model,folder,device):
    boxes = {}
    start=last=perf_counter()
    for n in range(0,815,16):
        indices=list(range(n,min(n+16,815),2))
        images=[cv2.imread(str(folder/f'f_{k:04d}.jpg'))[720:].copy() for k in indices]
        results=model.predict(images,imgsz=1280,conf=.2,rect=True,device=device,verbose=False)
        for k,image,r in zip(indices,images,results,strict=True):
            boxes[k]=[]
            for a,b,c,d,s,_ in r.boxes.data.cpu().tolist():
                if c-a<32 or d-b<24 or b<5:
                    continue
                side,share=bumper_alliance(image[int(b):int(d),int(a):int(c)])
                boxes[k].append([round(x,2) for x in (a,b,c,d,s)]+[side,share])
        if perf_counter()-last>15:
            last=perf_counter()
            print(n,round(last-start,1),flush=True)
    return boxes


def evaluate(root,folder,selected,q,dense=None,gallery=None):
    path=folder/f'{q}.json'
    rows=json.loads(path.read_text())
    if set(map(int,rows))!=set(range(0,815,2)):
        raise ValueError(f'Incomplete lower-view run {path}')
    data=json.loads((selected/f'{q}.json').read_text())
    ids=root/f'runs/2026cagle_qm{q}_retry2_ids'
    tracks=json.loads((ids/'tracklets.json').read_text())['frames']
    evidence=json.loads((ids/'evidence.json').read_text())
    if gallery:
        with np.load(gallery/f'qm{q}.npz',allow_pickle=False) as f:
            current={team:f[team] for team in f.files}
        resolve(data,track_votes(tracks,evidence,data['roster']),current,
                read_history(gallery,q,data['roster']))
    second=read_extra(dense/str(q)) if dense else None
    if dense and set(second)!=set(range(815)):
        raise ValueError('Incomplete detector cache')
    boxes=list(observations(data,tracks,second,evidence))
    def count():
        return sum(map(len,samples(edges(recover(deepcopy(data),boxes))).values()))
    before=count()
    stats=supplement(data,boxes,rows)
    return dict(qm=q,cameras=stats,before=before,after=count())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','folder','selected','results'):
        p.add_argument(name,type=Path)
    p.add_argument('--dense',type=Path)
    p.add_argument('--gallery',type=Path)
    p.add_argument('--device',default='cpu')
    p.add_argument('--matches',type=int,nargs='+',default=MATCHES)
    args=p.parse_args()
    args.folder.mkdir(exist_ok=True,parents=True)
    model=None
    with args.results.open('x') as out:
        for q in args.matches:
            path=args.folder/f'{q}.json'
            if not path.exists():
                if model is None:
                    from ultralytics import YOLO
                    model=YOLO(str(args.root/'runs/temporal_multicamera_v1/weights/best.pt'))
                rows=detect(model,args.root/f'matches/2026cagle_qm{q}/frames',args.device)
                path.write_text(json.dumps(rows))
            row=evaluate(args.root,args.folder,args.selected,q,args.dense,args.gallery)
            print(row,flush=True)
            print(json.dumps(row),file=out,flush=True)
