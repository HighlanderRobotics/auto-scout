"""Build a browser-local tracing sheet with raw footage, field transforms and roster only."""
import argparse
import json
from pathlib import Path

from benchmark_crabbots import MATCHES
from coverage_recovery import guard_for
from terrain import L,W


def prepare(root, maps):
    matches = {}
    for q in MATCHES:
        location = root/f'2026cagle_qm{q}'
        cfg = json.loads((location/'match_config.json').read_text())
        data = json.loads((maps/f'{q}.json').read_text())
        teams = cfg['blue'] + cfg['red']
        if teams != data['roster'] or len(data['frames'])!=815 or cfg['fps']!=5:
            raise ValueError(f'Unexpected timing or lineup on QM{q}')
        folder = (location/'frames').resolve()
        guard = guard_for(data)
        transforms = []
        for i,f in enumerate(data['frames']):
            if abs(f['video_s']-cfg['t0']-i/5)>.02 or not (folder/f'f_{i:04d}.jpg').exists():
                raise ValueError(f'Frame alignment error on QM{q} frame {i}')
            transforms.append(guard.at(i).flatten().tolist())
        matches[q] = dict(teams=teams,folder=folder.as_uri(),transforms=transforms)
    return dict(matches=matches,length=L,width=W)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('matches','maps','out'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    dataset=prepare(args.matches,args.maps)
    page=Path(__file__).with_suffix('.html').read_text()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(page.replace('__MATCHES__',json.dumps(dataset).replace('<','\\u003c')))
