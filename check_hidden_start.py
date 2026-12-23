"""Mask known openings and compare the earliest eligible exit against withheld observations."""
import argparse
import csv
import json
from math import dist
from pathlib import Path

import numpy as np

from benchmark_crabbots import MATCHES
from coverage_recovery import samples
from hidden_start import candidate, gates, propose, supported
from terrain import inches


def controls(data,folder,q):
    grid = samples(data)
    for index,t in enumerate(data['roster']):
        observed = grid[t]
        if not observed or min(observed)>=120:
            continue
        cam = index//3
        for start in range(120,146):
            masked = {j:p for j,p in observed.items() if j>=start}
            if candidate(masked,cam)!=start:
                continue
            motion = gates(data,folder,cam,start+8)
            # Remove detector evidence entirely to stress the image and geometry checks.
            route = propose(dict(grid,**{t:masked}),t,cam,[[] for _ in range(start)],start)
            accepted = bool(route) and supported(motion,start)
            errors = [dist(route[j],inches(p)) for j,p in observed.items() if j in route and
                      (p.get('method') in ('lane_camera','fragment_box','detector_track')
                       or (not p.get('estimated') and not p.get('bridged')))]
            yield dict(qm=q,team=t,first_frame=start,geometry=int(bool(route)),
                       motion=int(supported(motion,start)),accepted=int(accepted),
                       checked=len(errors),within_meter=sum(x<=1/.0254 for x in errors),
                       median_inches=round(float(np.median(errors)),2) if errors else '')
            break


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('maps','matches','out'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    with args.out.open('x') as f:
        writer = None
        for q in MATCHES:
            data = json.loads((args.maps/f'{q}.json').read_text())
            for row in controls(data,args.matches/f'2026cagle_qm{q}/frames',q):
                if writer is None:
                    writer = csv.DictWriter(f,row,lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                print(row,flush=True)
