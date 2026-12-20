"""Detect robots separately in both lower cameras of 1920x1080 Glendale videos."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2


def load_corner(path):
    import torch
    from ultralytics import RTDETR
    from ultralytics.nn.modules import block, conv, transformer, head
    from ultralytics.nn.tasks import RTDETRDetectionModel
    if hashlib.sha256(path.read_bytes()).hexdigest() != 'c8813cef6e1123b37b21952ef69ff7cd2ccffe1e9ff2383953c16cbfa3489137':
        raise ValueError('Unexpected Parallax corner checkpoint')
    approved = [RTDETRDetectionModel, head.RTDETRDecoder,
                torch.nn.modules.linear.NonDynamicallyQuantizableLinear]
    for module,names in [
        (block,'HGStem HGBlock RepC3'), (conv,'LightConv DWConv RepConv Conv Concat'),
        (transformer,'AIFI DeformableTransformerDecoderLayer DeformableTransformerDecoder MLP MSDeformAttn'),
        (torch.nn,'MaxPool2d ModuleList Linear SiLU BatchNorm2d Identity LayerNorm Sequential '
                  'MultiheadAttention Embedding GELU Upsample Conv2d Dropout ReLU')]:
        approved.extend(getattr(module,name) for name in names.split())
    with torch.serialization.safe_globals(approved):
        state = torch.load(path,map_location='cpu',weights_only=True)
    model = RTDETR('rtdetr-l.yaml')
    model.model = state['model'].float().eval()
    model.model.args = model.overrides.copy()
    model.ckpt = state
    if [model.names[i] for i in (1,3,4)] != ['robot','blue_bumper','red_bumper']:
        raise ValueError(model.names)
    return model


def run(args):
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model = load_corner(args.weights)
    print('Corner model loaded', flush=True)
    for q in args.matches:
        folder = args.root/f'matches/2026cagle_qm{q}/frames'
        out = args.out/str(q)
        out.mkdir(parents=True,exist_ok=True)
        manifest = out/'manifest.json'
        meta = dict(folder=str(folder.resolve()), size=640, crop=[720,1080,960])
        if manifest.exists() and json.loads(manifest.read_text()) != meta:
            raise ValueError('Incompatible corner cache')
        manifest.write_text(json.dumps(meta))
        start = perf_counter()
        for lo in range(0,args.frames,8):
            keys = list(range(lo,min(lo+8,args.frames)))
            dest = out/f'{lo:04d}.json'
            if dest.exists():
                if list(map(int,json.loads(dest.read_text()))) != keys:
                    raise ValueError('Partial corner chunk')
                continue
            rows = {}
            for k in keys:
                image = cv2.imread(str(folder/f'f_{k:04d}.jpg'))
                if image.shape[:2] != (1080,1920):
                    raise ValueError('Expected Glendale split broadcast')
                views = [image[720:,x:x+960].copy() for x in (0,960)]
                results = model.predict(views,device=args.device,imgsz=640,conf=.1,
                                        classes=[1,3,4],verbose=False)
                if len(results)!=2:
                    raise ValueError('Expected both camera outputs')
                rows[k] = [r.boxes.data.cpu().tolist() for r in results]
            temp = dest.with_suffix('.tmp')
            temp.write_text(json.dumps(rows))
            temp.replace(dest)
            print(q,keys[-1]+1,args.frames,round(perf_counter()-start,2),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('root','weights','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--matches',nargs='+',type=int,required=True)
    p.add_argument('--frames',type=int,default=815)
    p.add_argument('--device',default='mps')
    run(p.parse_args())
