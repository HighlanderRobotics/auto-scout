"""Glendale cropped-frame detector replay. Weights and frames are external."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2

MATCHES = (38,42,50,52,57,61,69)
HASHES = {'vA0':'c4601eb4bcb0fb5b8cb90039390bc9ad967996daec7d95495fda8b1a064e4933',
          'vH2':'64adab877b8d30b321a78dff91ac9ef99ab786211053437f73e8d4cd6ffb51aa'}


def crab_model(path, tag):
    import torch
    from ultralytics import YOLO
    from ultralytics.nn import modules as m
    from ultralytics.nn.modules import block
    from ultralytics.nn.tasks import DetectionModel
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=HASHES[tag]:
        raise ValueError('Unexpected detector checkpoint')
    classes = [DetectionModel]+[getattr(m,k,None) or getattr(block,k) for k in
        'Attention DWConv C3k Bottleneck DFL PSABlock C3k2 Concat Detect SPPF C2PSA Conv'.split()]
    classes += [getattr(torch.nn,k) for k in
        'Conv2d Sequential BatchNorm2d MaxPool2d Upsample SiLU Identity ModuleList'.split()]
    with torch.serialization.safe_globals(classes):
        state = torch.load(path,map_location='cpu',weights_only=True)
    # Load the checked network directly without a second pickle load.
    model = YOLO('yolo11n.yaml',task='detect')
    model.model = state['model'].float().eval()
    model.model.args = model.overrides.copy()
    model.ckpt = state
    if [model.names[i] for i in range(3)]!=['robot_red','robot_blue','bumper']:
        raise ValueError(model.names)
    return model


def run(args):
    from ultralytics import YOLO
    args.out.mkdir(parents=True)
    models = {'local':YOLO(str(args.root/'runs/temporal_multicamera_v1/weights/best.pt'))}
    models.update({k:crab_model(args.weights/(k+'.pt'),k) for k in HASHES})
    modes = [('local',960),('vA0',960),('vA0',1280),('vH2',1280)]
    def infer(tag,size,images):
        return [r.boxes.data.cpu().tolist() for r in models[tag].predict(
            images,conf=.1,imgsz=size,device=args.device,verbose=False,rect=True)]
    for n,q in enumerate(MATCHES):
        key = f'2026cagle_qm{q}'
        folder = args.root/'matches'/key
        cfg = json.loads((folder/'match_config.json').read_text())
        ref = json.loads((args.root/f'matches/{key}_retry2/match_config.json').read_text())
        assert all(ref[k]==cfg[k] for k in ('fps','t0','crop'))
        a,b,c,d = cfg['crop']
        ids = list(range((n*3)%20,815,20))
        images = [cv2.imread(str(folder/'frames'/f'f_{i:04d}.jpg'))[b:d,a:c].copy() for i in ids]
        for tag,size in modes[n%4:]+modes[:n%4]:
            if not n:
                for _ in range(2):
                    infer(tag,size,images[:4])
            start = perf_counter()
            boxes = []
            last = start
            retries = 0
            for i in range(0,len(images),4):
                batch = images[i:i+4]
                for im,rows in zip(batch,infer(tag,size,batch)):
                    if not rows:
                        # Ultralytics may skip the rest of a batch on an NMS timeout.
                        rows = infer(tag,size,[im])[0]
                        retries += 1
                    boxes.append(rows)
                if perf_counter()-last>15:
                    print(q,tag,len(boxes),'frames',flush=True)
                    last = perf_counter()
            elapsed = perf_counter()-start
            print(q,tag,size,len(ids),round(elapsed,2),flush=True)
            (args.out/f'{q}_{tag}_{size}.json').write_text(json.dumps(
                dict(seconds=elapsed,retries=retries,frames=ids,boxes=boxes,crop=cfg['crop'])))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','weights','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--device',default='mps')
    run(p.parse_args())
