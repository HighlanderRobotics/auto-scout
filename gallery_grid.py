"""Probe the blue starting area without requiring a main-camera detection."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from coverage_recovery import guard_for
from parallax_identity import load_models
from window_detector import patch_for,image


def extract(folder,data,encoder):
    from web.students.s4_embedder import field_deinterlace,pad_box
    guard = guard_for(data)
    crops,meta = [],[]
    for k in (0,200,400,600,800):
        img = image(folder,k)
        mat = np.linalg.inv(guard.at(k))
        for x in (100,120,140,160):
            for y in range(15,308,15):
                a,b,c,d = pad_box(patch_for(mat,x,y),.10,1920,720)
                crops.append(field_deinterlace(img[b:d,a:c]).copy())
                meta.append((k,x,y))
    vectors = encoder.embed_crops(crops,batch=16)
    if len(vectors)!=len(meta) or not np.isfinite(vectors).all():
        raise ValueError('Invalid appearance output')
    return meta,vectors.astype('float16')


if __name__=='__main__':
    import torch
    parser = argparse.ArgumentParser()
    for key in ('matches','models','maps','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--matches-to-test',nargs='+',type=int,required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    _,encoder = load_models(args.models,'cpu')
    args.out.mkdir()
    for q in args.matches_to_test:
        data = json.loads((args.maps/f'{q}.json').read_text())
        folder = args.matches/f'2026cagle_qm{q}'/'frames'
        print('Sampling',q,flush=True)
        meta,vectors = extract(folder,data,encoder)
        np.savez_compressed(args.out/f'grid_{q}.npz',meta=meta,vectors=vectors)
        print(q,len(vectors),flush=True)
