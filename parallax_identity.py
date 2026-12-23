"""Offline Parallax S1 + S4 feature extraction for cached Glendale V5 boxes."""
import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def load_models(folder, device, batch=16):
    from web.students.digit_reader import DigitReader
    from web.students import s4_embedder
    # timm 1.0.32 requires the local architecture name for checkpoint-only loads.
    s4_embedder.BACKBONE = s4_embedder.BACKBONE.removeprefix('timm/')
    digits = folder/'s1_digits.pt'
    appearance = folder/'s4_embedder.pt'
    for path, expected in [
        (digits,'9edc40fb5600a7e75b8c9d72b6d721d6a315361894f2b074c4b765dcb4973c62'),
        (appearance,'c84cb574ab087c8d90647e342ef9753a5bb1a17b35f0c77a1039ec315ceed0fc')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Unexpected checkpoint {path}')
    return DigitReader(digits,device,batch=2*batch), s4_embedder.S4Embedder(appearance,device)


def extract(folder, cfg, frames, reader, encoder, batch_size=16):
    from web.students.s4_embedder import field_deinterlace, pad_box
    a,b,c,d = cfg['crop']
    roster = {side:cfg[side] for side in ('red','blue')}
    robots, bumpers, robot_crops, digit_crops, colors = [], [], [], [], []
    for k,boxes in frames.items():
        image = cv2.imread(str(folder/'frames'/f'f_{int(k):04d}.jpg'))[b:d,a:c]
        h,w = image.shape[:2]
        for i,row in enumerate(boxes):
            if row[4] < .25 or row[5] not in (1,3,4):
                continue
            robot = row[5]==1
            x,y,u,v = pad_box(row[:4],.1 if robot else .25,w,h)
            if min(u-x,v-y)<8:
                continue
            crop = field_deinterlace(image[y:v,x:u]).copy()
            meta = dict(frame=int(k),index=i)
            if robot:
                robots.append(meta)
                robot_crops.append(crop)
            else:
                bumpers.append(meta)
                digit_crops.append(crop)
                colors.append('blue' if row[5]==3 else 'red')
    readings = reader.read(digit_crops,[roster]*len(bumpers),colors)
    vectors = encoder.embed_crops(robot_crops,batch=batch_size)
    if len(vectors)!=len(robots) or not np.isfinite(vectors).all():
        raise ValueError('Invalid embeddings')
    for meta,read in zip(bumpers,readings,strict=True):
        meta.update(read)
    return bumpers, robots, vectors


def run(args):
    import torch
    torch.set_num_threads(2)
    def check_disk():
        if shutil.disk_usage(args.models).free < args.min_free_mib*1024**2:
            raise RuntimeError('Low disk space. Resume with the same cache after freeing space.')
    check_disk()
    reader,encoder = load_models(args.models,args.device,args.batch_size)
    print('Loaded S1 and S4',args.device,flush=True)
    for q in args.matches:
        start = perf_counter()
        folder = args.root/f'matches/2026cagle_qm{q}'
        cfg = json.loads((folder/'match_config.json').read_text())
        dest = args.out/str(q)
        dest.mkdir(exist_ok=True,parents=True)
        counts = Counter()
        for lo in range(0,args.frames,16):
            check_disk()
            src = args.detections/str(q)/f'{lo:04d}.json'
            raw = src.read_bytes()
            sig = hashlib.sha256(raw).hexdigest()
            target = dest/f'{lo:04d}.npz'
            if target.exists():
                with np.load(target,allow_pickle=False) as old:
                    if str(old['digest'])!=sig:
                        raise ValueError('Detection cache changed')
                    bumpers = json.loads(str(old['bumpers']))
            else:
                batch = json.loads(raw)
                if list(map(int,batch))!=list(range(lo,min(lo+16,args.frames))):
                    raise ValueError('Misaligned frame interval')
                bumpers,robots,vectors = extract(folder,cfg,batch,reader,encoder,args.batch_size)
                tmp = target.with_suffix('.tmp')
                with tmp.open('wb') as out:
                    np.savez_compressed(out,digest=sig,robots=json.dumps(robots),
                                        bumpers=json.dumps(bumpers),vectors=vectors.astype('float16'))
                tmp.replace(target)
            counts.update(str(r['team']) for r in bumpers)
            print(q,lo,dict(counts),round(perf_counter()-start,2),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('root','models','detections','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--matches',type=int,nargs='+',required=True)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--min-free-mib',type=int,default=0)
    p.add_argument('--frames',type=int,default=815)
    p.add_argument('--device',default='cpu')
    run(p.parse_args())
