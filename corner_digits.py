"""Offline number reads on paired corner detections at times with missing robots."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2

from benchmark_crabbots import MATCHES
from compare_runs import iou
from evaluate_coverage_recovery import read_extra
from parallax_audit import pair_indices


def load_rows(direct,scales,lanes,q):
    rows,extra,more = [json.loads((f/f'{q}.json').read_text()) for f in (direct,scales,lanes)]
    for additions in (extra,more):
        for k,items in additions.items():
            rows[int(k)].extend(items)
    return rows


def queries(cache,rows):
    if set(cache)!=set(range(len(rows))):
        raise ValueError('Mismatched corner cache')
    for k,selected in enumerate(rows):
        if len(selected)>=6:
            continue
        for cam,boxes in enumerate(cache[k]):
            for i,j in pair_indices(boxes).items():
                a,b,c,d,s,_ = boxes[i]
                x,y,u,v,f,cls = boxes[j]
                side = 'blue' if cls==3 else 'red'
                if min(s,f)<.25 or c-a<40 or u-x<34 or v-y<10 or v<210:
                    continue
                if sum(r['side']==side for r in selected)>=3:
                    continue
                box = [960*cam+a,720+b,960*cam+c,720+d]
                if any(iou(box,z['box'])>.2 for z in selected):
                    continue
                yield dict(k=k,cam=cam,side=side,box=box,bumper=[x,y,u,v],score=s)


def registered_queries(base,cache):
    """Target both accepted views, irrespective of any missing main detections."""
    from parallax_fusion import camera_rows, validate, project
    accepted = set()
    for cam in (0,1):
        source = list(camera_rows(cache,cam))
        matrix,_ = validate(base,source,cam)
        if matrix is None:
            continue
        for k,uv,_,_,box in source:
            if project(uv,matrix) is not None:
                accepted.add((k,tuple(box)))
    for task in queries(cache,[[] for _ in cache]):
        if (task['k'],tuple(task['box'])) in accepted:
            yield task


def run(args):
    import torch
    from web.students.digit_reader import DigitReader
    from web.students.s4_embedder import field_deinterlace,pad_box
    torch.set_num_threads(3)
    if hashlib.sha256(args.weights.read_bytes()).hexdigest()!='9edc40fb5600a7e75b8c9d72b6d721d6a315361894f2b074c4b765dcb4973c62':
        raise ValueError('Unexpected S1 checkpoint')
    reader = DigitReader(args.weights,args.device,batch=8)
    args.out.mkdir(parents=True)
    for q in MATCHES:
        folder = args.matches/f'2026cagle_qm{q}'
        cfg = json.loads((folder/'match_config.json').read_text())
        roster = {s:cfg[s] for s in ('red','blue')}
        rows = load_rows(args.direct,args.scales,args.lanes,q)
        cache = read_extra(args.corners/str(q))
        if args.registered:
            base = json.loads((args.registered/f'{q}.json').read_text())
            tasks = list(registered_queries(base,cache))
        else:
            tasks = list(queries(cache,rows))
        start = perf_counter()
        print(q,len(tasks),flush=True)
        with (args.out/f'{q}.jsonl').open('x') as dest:
            for offset in range(0,len(tasks),32):
                batch = tasks[offset:offset+32]
                crops = []
                prev = None
                for r in batch:
                    k,cam = r['k'],r['cam']
                    if k!=prev:
                        frame = cv2.imread(str(folder/'frames'/f'f_{k:04d}.jpg'))
                        prev = k
                    x,y,u,v = pad_box(r['bumper'],.25,960,360)
                    crops.append(field_deinterlace(frame[720+y:720+v,cam*960+x:cam*960+u]).copy())
                reads = reader.read(crops,[roster]*len(batch),[r['side'] for r in batch])
                for r,result in zip(batch,reads,strict=True):
                    print(json.dumps(dict(r,ocr=result)),file=dest)
                dest.flush()
                print(q,offset+len(batch),round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('matches','weights','direct','scales','lanes','corners','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--registered',type=Path)
    p.add_argument('--device',default='cpu')
    run(p.parse_args())
