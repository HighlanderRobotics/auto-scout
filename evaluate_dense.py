"""Glendale comparison of direct detections and supported positions, kept separate."""
import argparse
import csv
import json
import numpy as np
from collections import Counter
from copy import deepcopy
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import compare_local
from coverage_recovery import apply, direct, observations, project_boxes, samples, track_votes
from evaluate_coverage_recovery import read_extra
from evaluate_selective import snapshot
from missing_identity import resolve
from score_crabbots import visible_hits
from selective_recovery import read_history
from terrain import upgrade


def measure(data, primary, combined, q):
    manual = json.loads((Path(__file__).parent/'results/glendale_visible_centers.json').read_text())
    marked = {MATCHES.index(q)*3+i*20:pts for i,pts in zip((3,18,35),manual[str(q)])}
    counts=Counter()
    for tag,rows in [('local',primary),('both',combined)]:
        for k in range(len(rows)):
            chosen=direct(rows,k)
            counts[tag+'_boxes']+=len(chosen)
            counts[tag+'_six']+=int(len(chosen)==6)
            if k in marked:
                counts[tag+'_reviewed']+=len(chosen)
                counts[tag+'_hits']+=visible_hits(marked[k],chosen)
    counts['visible']=sum(map(len,marked.values()))
    return counts


def replay(root, dense, selected, gallery, out, q, skip_complete=False, unfiltered=False, lane_frames=None, refine=False, parallax=None, temporal=False, corners=None, save_direct=False):
    key=f'2026cagle_qm{q}_retry2'
    ids=root/f'{key}_ids'
    tracks=json.loads((ids/'tracklets.json').read_text())['frames']
    evidence=json.loads((ids/'evidence.json').read_text())
    base=upgrade(json.loads((root/f'{key}_map/paths.json').read_text()))
    before=samples(base)
    data=json.loads((selected/f'{q}.json').read_text())
    original=snapshot(data)
    with np.load(gallery/f'qm{q}.npz',allow_pickle=False) as f:
        current={team:f[team] for team in f.files}
    history=read_history(gallery,q,data['roster'])
    changes=resolve(data,track_votes(tracks,evidence,data['roster']),current,history)
    extra=read_extra(dense/str(q))
    assert set(extra)==set(range(815))
    project = project_boxes if unfiltered else observations
    primary=list(project(data,tracks,None,evidence))
    if skip_complete:
        extra={k:v for k,v in extra.items() if len(direct(primary,k))<6}
    additional = None
    if parallax:
        from evaluate_parallax import proposals
        raw = read_extra(parallax/str(q))
        if set(raw)!=set(range(815)):
            raise ValueError('Missing Parallax frames')
        additional = {k:proposals(v) for k,v in raw.items()}
    combined=list(project(data,tracks,extra,evidence,additional=additional))
    reports = []
    weak = 0
    if temporal:
        from supported_detections import supplement
        weak = supplement(data,combined,extra)
    if corners:
        from parallax_fusion import supplement as fuse_corners
        corner_data = read_extra(corners/str(q))
        if set(corner_data)!=set(range(815)):
            raise ValueError('Missing corner frames')
        reports = fuse_corners(data,combined,corner_data)
        data['summary']['corner_fits'] = reports
    if save_direct:
        direct_folder = out/'direct'
        direct_folder.mkdir(exist_ok=True)
        (direct_folder/f'{q}.json').write_text(json.dumps(
            [direct(combined,k) for k in range(len(combined))]))
    counts=measure(data,primary,combined,q)
    if temporal:
        counts['weak_supported'] = weak
    if corners:
        counts['corner_boxes'] = sum(r['added'] for r in reports)
    counts["vh2_frames"]=len(extra)
    local=apply(deepcopy(data),tracks,evidence,boxes=primary)
    lanes = None
    lane_history = None
    if lane_frames:
        from lane_camera import extract
        import cv2
        from time import perf_counter
        start = perf_counter()
        lanes = extract(lane_frames/f'2026cagle_qm{q}/frames',len(data['frames']))
        image = cv2.imread(str(lane_frames/f'2026cagle_qm{q}/frames/f_0100.jpg'))
        lane_history = image,out/'lane_history',f'2026cagle_qm{q}'
        counts['side_read_s'] = round(perf_counter()-start,3)
        if not lanes:
            raise ValueError('Expected split broadcast frames')
    result=apply(data,tracks,evidence,extra,boxes=combined,lanes=lanes,lane_history=lane_history,refine=refine)
    if lane_frames:
        counts['lane_supported'] = result['summary']['coverage_pass']['methods'].get('lane_camera',0)
        counts['lane_motion'] = result['summary']['coverage_pass']['methods'].get('lane_motion',0)
    assert counts["both_boxes"]==result["summary"]["coverage_pass"]["direct_candidates"]
    counts['before']=sum(map(len,before.values()))
    counts['local_map']=sum(map(len,samples(local).values()))
    counts['combined_map']=sum(map(len,samples(result).values()))
    counts['roster_slots']=len(data['roster'])*len(data['frames'])
    counts['identity_changes']=sum(change['reassigned'] for change in changes)
    check=compare_local(original,snapshot(result))
    assert not sum(n for k,n in check.items() if k!='same')
    counts['original_boxes']=check['same']
    for team,pts in samples(result).items():
        for p in pts.values():
            if not p.get('estimated'):
                counts['original_named']+=1
            elif p['method'] in ('appearance','anonymous','high_res','appearance_reassignment',
                                 'ocr_reassignment','detector_track','lane_camera','fragment_box','opening_handoff'):
                counts['estimated_identity']+=1
            else:
                counts['estimated_motion']+=1
    assert sum(counts[k] for k in ('original_named','estimated_identity','estimated_motion'))==counts['combined_map']
    (out/f'{q}.json').write_text(json.dumps(result))
    return dict(qm=q,**counts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','dense','selected','gallery','out'):
        p.add_argument(name,type=Path)
    p.add_argument("--refine",action="store_true",help="Use the current app continuity and opening pass")
    p.add_argument("--lane-frames",type=Path)
    p.add_argument("--parallax",type=Path)
    p.add_argument("--temporal",action="store_true")
    p.add_argument("--corners",type=Path)
    p.add_argument("--save-direct",action="store_true")
    p.add_argument("--unfiltered",action="store_true",help="Measure the effect of static clutter screening")
    p.add_argument("--skip-complete",action="store_true")
    p.add_argument('--matches',nargs='+',type=int,default=MATCHES)
    args=p.parse_args()
    args.out.mkdir(parents=True)
    with (args.out/'dense.csv').open('x') as f:
        for i,q in enumerate(args.matches):
            row=replay(args.root,args.dense,args.selected,args.gallery,args.out,q,args.skip_complete,args.unfiltered,args.lane_frames,args.refine,args.parallax,args.temporal,args.corners,args.save_direct)
            if not i:
                writer=csv.DictWriter(f,row.keys(),lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row,flush=True)
