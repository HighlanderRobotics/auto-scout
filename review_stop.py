"""Local review of a reconstructed stop and the earlier competing path."""
import argparse
import json
from pathlib import Path

import numpy as np

from coverage_recovery import guard_for,samples
from terrain import inches,L,W


def location(guard,k,p):
    x,y = inches(p)
    u,v,s = np.linalg.solve(guard.at(k),[100*x/L,100*(y+15)/W,1])
    return [round(u/s),round(v/s)-20]


def build(original,revised,folder,output,boxes=None):
    if original['roster']!=revised['roster'] or original['frames']!=revised['frames']:
        raise ValueError('Mismatched replays')
    guard = guard_for(original)
    old = samples(original)
    stops = {}
    for t,points in samples(revised).items():
        for k,p in points.items():
            if p==old[t].get(k):
                continue
            mode = p.get('method')
            if mode not in ('stop_box','stop_template','stop_motion'):
                raise ValueError('Unexpected map change')
            prior = location(guard,k,old[t][k]) if k in old[t] else None
            stops.setdefault(k,[]).append(dict(team=t,mode=mode,box=p.get('box'),
                xy=location(guard,k,p),previous=prior,bands=p['matching_bands']))
    if not stops:
        raise ValueError('No reconstructed stop')
    frames = [[f['t'],[]] for f in original['frames']]
    if not all((folder/f'f_{k:04d}.jpg').is_file() for k in range(len(frames))):
        raise FileNotFoundError(folder)
    template = Path(__file__).with_name('review_crossings.html').read_text()
    data = dict(stops=stops,candidates=boxes or {},extra={},lanes={},frames=frames,
                groups=[],url=folder.resolve().as_uri(),match=folder.parent.name)
    output.write_text(template.replace('__DATA__',json.dumps(data).replace('<','\\u003c')))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('original','revised','folder','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--boxes',type=Path)
    args = p.parse_args()
    build(json.loads(args.original.read_text()),json.loads(args.revised.read_text()),args.folder,args.output,
          json.loads(args.boxes.read_text()) if args.boxes else None)
