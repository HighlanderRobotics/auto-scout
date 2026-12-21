"""High-resolution vH2 inference with replayable crop manifests."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import cv2
from benchmark_crabbots import MATCHES,crab_model


def run(args):
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model = crab_model(args.weights,'vH2')
    args.out.mkdir(exist_ok=True,parents=True)
    for q in MATCHES:
        start = perf_counter()
        folder = args.matches/f'2026cagle_qm{q}/frames'
        tasks = json.loads((args.queries/f'{q}.json').read_text())
        dest = args.out/f'{q}.json'
        if dest.exists():
            if [r['query'] for r in json.loads(dest.read_text())]!=tasks:
                raise ValueError('Incompatible window cache')
            continue
        rows = []
        for i in range(0,len(tasks),4):
            batch = tasks[i:i+4]
            images = []
            for item in batch:
                k,x,y = item['k'],item['left'],item['top']
                frame = cv2.imread(str(folder/f'f_{k:04d}.jpg'))
                images.append(frame[y:y+256,x:x+384].copy())
            results = model.predict(images,device=args.device,imgsz=576,rect=True,conf=.06,verbose=False)
            for query,r in zip(batch,results,strict=True):
                rows.append(dict(query=query,boxes=r.boxes.data.cpu().tolist()))
            if i%32==0 or len(rows)==len(tasks):
                print(q,len(rows),len(tasks),round(perf_counter()-start,2),flush=True)
        temp = dest.with_suffix('.tmp')
        temp.write_text(json.dumps(rows))
        temp.replace(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('matches','weights','queries','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--device',default='mps')
    run(p.parse_args())
