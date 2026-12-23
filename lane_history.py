"""Re-register earlier side cameras using field features, without saving video."""
from pathlib import Path
import re

import cv2
import numpy as np


def features(image,side):
    roi = image[720:,960*side:960*(side+1)]
    if side:
        roi = cv2.flip(roi,1)
    mask = np.zeros(roi.shape[:2],np.uint8)
    # Exclude the static broadcast title strip, bottom event banner and watermark.
    mask[60:280,8:940] = 255
    points,descriptors = cv2.SIFT_create(nfeatures=1800).detectAndCompute(roi,mask)
    if descriptors is None or len(points)<50:
        return None
    return np.float32([p.pt for p in points]),descriptors


def align(current,previous,offset):
    """Transfer a linear projection through a locally near-translation warp."""
    if current is None or previous is None:
        return None
    matches = cv2.BFMatcher().knnMatch(previous[1],current[1],k=2)
    matches = [pair[0] for pair in matches if len(pair)==2 and pair[0].distance<.72*pair[1].distance]
    if len(matches)<40:
        return None
    x = np.float32([previous[0][m.queryIdx] for m in matches])
    y = np.float32([current[0][m.trainIdx] for m in matches])
    h,mask = cv2.findHomography(x,y,cv2.RANSAC,3)
    if h is None or mask.sum()<40:
        return None
    extent = np.ptp(x[mask.ravel()==1],axis=0)
    if extent[0]<400 or extent[1]<110:
        return None
    grid = np.float32([[[u*2.55+offset[0],v*.31+offset[1]]
                        for u in (100,130,160) for v in (25,85)]])
    target = cv2.perspectiveTransform(grid,h)
    displacement = (target-grid)[0]
    if not np.isfinite(displacement).all() or np.ptp(displacement,axis=0).max()>14:
        return None
    return np.array(offset)+np.median(displacement,axis=0)


def consensus(votes):
    if len(votes)<2:
        return None
    points = np.array(votes)
    mid = np.median(points,axis=0)
    good = points[np.linalg.norm((points-mid)/[2.55,.31],axis=1)<=22]
    if len(good)<2 or len(good)*2<=len(points):
        return None
    return tuple(map(float,np.median(good,axis=0)))


def previous(root,match,side):
    key = re.fullmatch(r'([0-9]{4}[a-z0-9]+)_qm([0-9]+)',match or '')
    if not key:
        return None,[]
    folder = Path(root)/key[1]/str(side)
    folder.mkdir(parents=True,exist_ok=True)
    number = int(key[2])
    files = sorted((int(p.stem),p) for p in folder.glob('*.npz')
                   if p.stem.isdigit() and int(p.stem)<number)
    return folder/f'{number}.npz',[p for _,p in files[-6:]]


def update(image,side,root,match,report):
    """Only direct, validated fits enter future votes. Transfers never cascade."""
    path,files = previous(root,match,side)
    if not path or image is None or image.shape[:2]!=(1080,1920):
        return None
    current = features(image,side)
    if current is None:
        return None
    if report['accepted']:
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as out:
            np.savez_compressed(out,xy=current[0],descriptor=current[1],offset=report['offset'])
        tmp.replace(path)
        return None
    votes = []
    for file in files:
        with np.load(file,allow_pickle=False) as saved:
            vote = align(current,(saved['xy'],saved['descriptor']),saved['offset'])
            if vote is not None:
                votes.append(vote)
    report['prior_votes'] = [v.tolist() for v in votes]
    return consensus(votes)
