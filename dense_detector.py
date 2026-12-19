"""Cache a second robot detector at every sample. Resume at complete chunks."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2

from benchmark_crabbots import crab_model


def cache(model,folder,out,crop,indices,device,on_frame=None):
    a,b,c,d = crop
    out.mkdir(parents=True,exist_ok=True)
    start = perf_counter()
    def infer(images):
        return [r.boxes.data.cpu().tolist() for r in model.predict(
            images,device=device,verbose=False,imgsz=1280,conf=.06,rect=True)]
    for lo in range(0,len(indices),32):
        chunk = indices[lo:lo+32]
        path = out/f'{lo:04d}.json'
        if path.exists():
            if list(map(int,json.loads(path.read_text())))!=chunk:
                raise ValueError('Cache does not match requested indices')
            continue
        rows = {}
        for i in range(0,len(chunk),4):
            keys = chunk[i:i+4]
            images = []
            for k in keys:
                frame = cv2.imread(str(folder/f'f_{k:04d}.jpg'))
                if on_frame:
                    on_frame(k,frame)
                images.append(frame[b:d,a:c].copy())
            for k,im,boxes in zip(keys,images,infer(images),strict=True):
                rows[k] = boxes or infer([im])[0]
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(rows))
        tmp.replace(path)
        print(out.name,lo+len(chunk),len(indices),round(perf_counter()-start,1),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','weights','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--device',default='mps')
    p.add_argument('--matches',type=int,nargs='+',default=[57,61,69,38,42,52,50])
    args = p.parse_args()
    model = crab_model(args.weights/'vH2.pt','vH2')
    for q in args.matches:
        key = f'2026cagle_qm{q}'
        folder = args.root/'matches'/key
        cfg = json.loads((folder/'match_config.json').read_text())
        ref = json.loads((args.root/f'matches/{key}_retry2/match_config.json').read_text())
        assert all(ref[k]==cfg[k] for k in ('fps','t0','crop'))
        cache(model,folder/'frames',args.out/str(q),cfg['crop'],list(range(815)),args.device)


def detect_all(data,cfg,run,weights,on_frame=None):
    """Use a separate cache per tracker run. Only resume compatible frame sets."""
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = crab_model(weights,'vH2')
    output = run/'vh2_1280'
    output.mkdir(exist_ok=True)
    indices = list(range(len(data['frames'])))
    meta = dict(crop=list(cfg['crop']),frames=str(Path(cfg['frames']).resolve()),
                t0=cfg['t0'],fps=cfg['fps'],samples=len(indices))
    manifest = output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=meta:
        raise ValueError('Detector cache belongs to a different video interval. Use a new run.')
    manifest.write_text(json.dumps(meta))
    cache(model,Path(cfg['frames']),output,cfg['crop'],indices,device,on_frame)
    boxes = {}
    for f in output.glob('[0-9]*.json'):
        boxes.update({int(k):v for k,v in json.loads(f.read_text()).items()})
    if set(boxes)!=set(indices):
        raise ValueError('Missing or extra frames in second detector cache')
    return boxes
