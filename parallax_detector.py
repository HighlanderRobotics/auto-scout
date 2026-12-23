"""Cache Team Paradox main-view robot and bumper detections without fuel boxes."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2

from benchmark_crabbots import MATCHES

MAIN_SHA = 'be5f2624a0b4ab5c28df8b74dbd1d4fe0b01e6c0c18ed12fc2af069166a69c2d'


def load_main(path):
    import torch
    from ultralytics import YOLO
    from ultralytics.nn import modules as m
    from ultralytics.nn.modules import block
    from ultralytics.nn.tasks import DetectionModel

    if hashlib.sha256(path.read_bytes()).hexdigest() != MAIN_SHA:
        raise ValueError('Unexpected Parallax main checkpoint')
    classes = [DetectionModel]+[getattr(m,k,None) or getattr(block,k) for k in
        'Attention DWConv C3k Bottleneck PSABlock C3k2 Concat Detect SPPF C2PSA Conv'.split()]
    classes += [getattr(torch.nn,k) for k in
        'Conv2d Sequential BatchNorm2d MaxPool2d Upsample SiLU Identity ModuleList'.split()]
    with torch.serialization.safe_globals(classes):
        state = torch.load(path, map_location='cpu', weights_only=True)
    model = YOLO('yolo26n.yaml', task='detect')
    model.model = state['model'].float().eval()
    model.model.args = model.overrides.copy()
    model.ckpt = state
    print(model.names, flush=True)
    if [model.names[i] for i in (1,3,4)] != ['robot','blue_bumper','red_bumper']:
        raise ValueError(model.names)
    return model


def run(args):
    model = load_main(args.weights)
    for q in args.matches:
        folder = args.root / f'matches/2026cagle_qm{q}'
        cfg = json.loads((folder/'match_config.json').read_text())
        ref = json.loads((folder.parent/(folder.name+'_retry2')/'match_config.json').read_text())
        meta = {k:cfg[k] for k in ('crop','fps','t0')}
        if any(ref[k]!=v for k,v in meta.items()):
            raise ValueError('Misaligned frame archive')
        a,b,c,d = cfg['crop']
        out = args.out / str(q)
        out.mkdir(parents=True, exist_ok=True)
        manifest = out/'manifest.json'
        meta.update(size=args.size, sha=MAIN_SHA, root=str(folder.resolve()))
        if manifest.exists() and json.loads(manifest.read_text()) != meta:
            raise ValueError('Incompatible cache')
        manifest.write_text(json.dumps(meta))
        start = perf_counter()
        for lo in range(0,args.frames,16):
            dest = out/f'{lo:04d}.json'
            keys = list(range(lo,min(lo+16,args.frames)))
            if dest.exists():
                if list(map(int,json.loads(dest.read_text()))) != keys:
                    raise ValueError('Incomplete chunk')
                continue
            rows = {}
            for offset in range(0,len(keys),4):
                batch = keys[offset:offset+4]
                images = [cv2.imread(str(folder/f'frames/f_{k:04d}.jpg'))[b:d,a:c].copy()
                          for k in batch]
                results = model.predict(images, device=args.device, imgsz=args.size,
                                        rect=True, verbose=False, conf=.06, classes=[1,3,4])
                for k,r in zip(batch,results,strict=True):
                    rows[k] = r.boxes.data.cpu().tolist()
            temp = dest.with_suffix('.tmp')
            temp.write_text(json.dumps(rows))
            temp.replace(dest)
            print(q,keys[-1]+1,args.frames,round(perf_counter()-start,2),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('root','weights','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--matches',nargs='+',type=int,default=[57,38,61,42,50,52,69])
    p.add_argument('--frames',type=int,default=815)
    p.add_argument('--size',type=int,default=960)
    p.add_argument('--device',default='mps')
    run(p.parse_args())
