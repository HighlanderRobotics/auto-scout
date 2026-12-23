"""Replay full Glendale maps and mask two seconds per 20s block."""
import csv
import json
import sys
from pathlib import Path
from time import perf_counter
from math import dist
from statistics import median
from compare_runs import compare_local
from terrain import reliable_anchors, reconstruct, inches
from path_completion import complete


def replay(path):
    data = json.loads(path.read_text())
    frames = data['frames']
    fps = data['fps']
    if len(frames)!=815 or fps!=5 or len(data["roster"])!=6:
        return
    def snapshot():
        return {f['t']:dict(robots=[dict(track=r['id'],box=tuple(r['box']),
                    team=r['id'].split(':')[0] if ':' in r['id'] else 'unknown')
                    for r in f['robots']]) for f in frames}
    initial = snapshot()
    tracks = [reliable_anchors(t['points'])[0] for t in data['tracks']]
    def compare(raw):
        start = perf_counter()
        old = [reconstruct(t,fps) for t in raw]
        middle = perf_counter()
        new = complete(raw,frames,fps)
        end = perf_counter()
        def raster(paths):
            return {(i,p['t']):p for i,t in enumerate(paths) for p in t}
        return raster(old),raster(new),middle-start,end-middle
    old,new,before,after = compare(tracks)
    stable = compare_local(initial, snapshot())
    assert not sum(v for k,v in stable.items() if k!='same')
    grid = {(i,f['t']) for f in frames for i in range(6)}
    observed = {(i,p['t']) for i,t in enumerate(tracks) for p in t}
    assert all(old[k]==new[k] for k in observed)
    assert (grid & old.keys()) <= new.keys()
    row = dict(match=path.parent.name,total=len(grid),unchanged_boxes=stable["same"],observed=len(grid & observed),
               baseline=len(grid & old.keys()),updated=len(grid & new.keys()),
               linked=sum(p.get('method')=='anonymous' for p in new.values()),
               old_ms=round(1000*before,2),new_ms=round(1000*after,2))
    # Hide all six identities together, first removing boxes, then restoring
    # the same detections with fresh anonymous IDs. No original names in IDs.
    hidden = {}
    masked = [[] for t in tracks]
    for i,t in enumerate(tracks):
        for p in t:
            if 9<=p['t']%20<11 and not p.get('bridged'):
                hidden[i,p['t']]=p
            else:
                masked[i].append(p)
    old,new,_,_ = compare(masked)
    common = hidden.keys() & old.keys() & new.keys()
    row.update(masked=len(hidden),common=len(common))
    for label,res in [('base',old),('smooth',new)]:
        errors = [dist(inches(hidden[k]),inches(res[k])) for k in common]
        row[label+'_sum_in']=round(sum(errors),3)
        row[label+'_1m']=sum(x<=39.37 for x in errors)
    by_time = {f['t']:f for f in frames}
    for (i,t),p in hidden.items():
        by_time[t]['robots'].append(dict(id=f'umask{i}',field=[p['x'],p['y']],confidence=p['confidence']))
    paths = complete(masked,frames,fps)
    claims = [(i,p) for i,pts in enumerate(paths) for p in pts if p.get('method')=='anonymous' and p['source_id'].startswith('umask')]
    row.update(claims=len(claims),correct=sum(p['source_id']==f'umask{i}' for i,p in claims))
    return row


if __name__=='__main__':
    rows=[]
    for path in sorted(Path(sys.argv[1]).glob('2026cagle_qm*_map/paths.json')):
        row=replay(path)
        if row:
            rows.append(row)
            if len(rows)%10==0:
                print(len(rows),flush=True)
    with open(sys.argv[2],'x') as out:
        writer=csv.DictWriter(out,rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),{k:(median if k.endswith('_ms') else sum)(r[k] for r in rows) for k in rows[0] if k!='match'})
