"""Run vH2 only where the archived local detector has fewer than six boxes."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2

from benchmark_crabbots import crab_model
from score_crabbots import FieldGuard, load_calibration, rescue, select


def run(root,weights,out,device,q):
    out.mkdir(parents=True)
    start = perf_counter()
    model = crab_model(weights/'vH2.pt','vH2')
    match = f'2026cagle_qm{q}'
    folder = root/'matches'/match
    cal = root/f'matches/{match}_retry2/calibration.json'
    guard = FieldGuard(*load_calibration(cal),5)
    cfg = json.loads((folder/'match_config.json').read_text())
    saved = json.loads((root/f'runs/{match}_retry2_ids/tracklets.json').read_text())
    a,b,c,d = cfg['crop']
    jobs,local,extra = [],{},{}
    for k,f in enumerate(saved['frames']):
        assert f['index']==k and abs(f['t']-cfg['t0']-k/5)<.001
        rows = [[x-a,y-b,u-a,v-b,r['confidence'],0] for r in f['detections']
                for x,y,u,v in [r['box']]]
        local[k] = select(rows,cfg['crop'],guard,k,False)
        if len(local[k])<6:
            jobs.append(k)
    print('Needs search:',len(jobs),flush=True)
    last = start
    retries = 0
    for i in range(0,len(jobs),4):
        ids = jobs[i:i+4]
        images = [cv2.imread(str(folder/'frames'/f'f_{k:04d}.jpg'))[b:d,a:c].copy() for k in ids]
        def infer(batch):
            return [r.boxes.data.cpu().tolist() for r in model.predict(batch,device=device,
                    verbose=False,imgsz=1280,conf=.1,rect=True)]
        for k,im,rows in zip(ids,images,infer(images)):
            if not rows:
                retries+=1
                rows = infer([im])[0]
            extra[k] = rows
        if perf_counter()-last>15:
            print(i+len(ids),len(jobs),'elapsed',round(perf_counter()-start,2),flush=True)
            last = perf_counter()
    for conf in (.3,.2,.1):
        counts = []
        for k,boxes in local.items():
            rows = select(extra.get(k,[]),cfg['crop'],guard,k,True,conf)
            counts.append((min(len(boxes),6),len(rescue(boxes,rows))))
        before,after = map(sum,zip(*counts[:815]))
        print(conf,before,after,after/4890,flush=True)
    (out/'extra.json').write_text(json.dumps(extra))
    print('Total supplemental seconds',perf_counter()-start,'retries',retries,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ['root','weights','out']:
        p.add_argument(k,type=Path)
    p.add_argument('--device',default='mps')
    p.add_argument('--qm',default=50,type=int)
    args = p.parse_args()
    run(args.root,args.weights,args.out,args.device,args.qm)
