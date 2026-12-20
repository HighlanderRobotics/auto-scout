"""Compare Parallax, local+vH2 and three-model fusion on identical 5 Hz frames."""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from benchmark_crabbots import MATCHES
from coverage_recovery import observations, direct
from evaluate_coverage_recovery import read_extra
from score_crabbots import visible_hits


def proposals(rows):
    """Attach an overlapping bumper to at most one robot, in crop pixels."""
    robots = [r for r in rows if r[5] == 1 and r[4] >= .1]
    bumpers = [r for r in rows if r[5] in (3, 4) and r[4] >= .2]
    pairs = []
    for i,(a,b,c,d,score,_) in enumerate(robots):
        for j,(x,y,u,v,s,cls) in enumerate(bumpers):
            area = (u-x)*(v-y)
            if area <= 0 or not b+.35*(d-b) < (y+v)/2 <= d+5:
                continue
            overlap = max(0,min(c,u)-max(a,x))*max(0,min(d+5,v)-max(b,y))/area
            if overlap >= .6:
                pairs.append((overlap*s*score,i,j))
    sides, used = {}, set()
    for _,i,j in sorted(pairs, reverse=True):
        if i not in sides and j not in used:
            used.add(j)
            sides[i] = 'blue' if bumpers[j][5] == 3 else 'red'
    return [(r[:4],r[4],sides.get(i),'parallax') for i,r in enumerate(robots)]


def marks(q):
    folder = Path(__file__).parent/'results'
    i = MATCHES.index(q)
    for file,frames in [('centers',[i*3+j*20 for j in (3,18,35)]),
                        ('extra',[35+i*7,230+i*53])]:
        points = json.loads((folder/f'glendale_visible_{file}.json').read_text())[str(q)]
        yield from zip(frames,points,strict=True)


def compare(root, dense, folder, q, partial=False):
    key = f'2026cagle_qm{q}_retry2'
    ids = root/f'{key}_ids'
    tracks = json.loads((ids/'tracklets.json').read_text())['frames']
    evidence = json.loads((ids/'evidence.json').read_text())
    data = json.loads((root/f'{key}_map/paths.json').read_text())
    extra = read_extra(dense/str(q))
    raw = read_extra(folder/str(q))
    n = len(raw)
    if not n or set(raw)!=set(range(n)) or (not partial and n!=815) or set(extra)!=set(range(815)):
        raise ValueError('Incomplete or misaligned predictions')
    data['frames'] = data['frames'][:n]
    px = {k:proposals(r) for k,r in raw.items()}
    empty = [dict(frame,detections=[]) for frame in tracks]
    for name,track,aux,det in [('baseline',tracks,extra,None),
                               ('v5',empty,None,px),('combined',tracks,extra,px)]:
        boxes = list(observations(data,track,aux,evidence,additional=det))
        chosen = [direct(boxes,k) for k in range(n)]
        counts = Counter(map(len,chosen))
        result = dict(qm=q,model=name,slots=6*n,direct=sum(map(len,chosen)),six=counts[6],
                      visible=0,hits=0,reviewed=0)
        for k,points in marks(q):
            if k<n:
                result['visible'] += len(points)
                result['hits'] += visible_hits(points,chosen[k])
                result['reviewed'] += len(chosen[k])
        yield result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('root','dense','folder'):
        p.add_argument(key,type=Path)
    p.add_argument('--matches',type=int,nargs='+',default=MATCHES)
    p.add_argument('--partial',action='store_true')
    args = p.parse_args()
    writer = None
    for q in args.matches:
        for row in compare(args.root,args.dense,args.folder,q,args.partial):
            if writer is None:
                writer = csv.DictWriter(sys.stdout,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()
