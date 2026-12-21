"""Local video review of changed assignments, without exposing raw footage in the repo."""
import argparse
import json
from pathlib import Path
from itertools import groupby
from coverage_recovery import samples


def build(original, revised, folder, output, lanes=None, extra=None, candidates=None):
    old,new = samples(original),samples(revised)
    teams = original['roster']
    frames = []
    for k,frame in enumerate(original['frames']):
        assert sorted((p[k]['x'],p[k]['y']) for p in old.values() if k in p)==sorted(
            (p[k]['x'],p[k]['y']) for p in new.values() if k in p)
        changed = []
        for t in teams:
            p = new[t].get(k)
            if (p and p.get('method') in ('parallax_relabel','corner_relabel','event_gallery')
                    and p!=old[t].get(k)):
                changed.append([p['original_team'],t,round(p['x'],2),round(p['y'],2),
                                bool(p.get('by_exclusion'))])
        frames.append([frame['t'],changed])
    groups = []
    for _,members in groupby(enumerate(k for k,(_,rows) in enumerate(frames) if rows),
                            key=lambda row:row[1]-row[0]):
        keys = [k for _,k in members]
        groups.append([keys[0],keys[-1]])
    assert all((folder/f'f_{k:04d}.jpg').is_file() for k in range(len(frames)))
    supplemental = {}
    if extra is not None:
        if revised['frames']!=extra['frames'] or revised['roster']!=extra['roster']:
            raise ValueError('Mismatched maps')
        for t,pts in samples(extra).items():
            if any(pts.get(k)!=p for k,p in new[t].items()):
                raise ValueError('Original points changed')
            for k in sorted(pts.keys()-new[t].keys()):
                p = pts[k]
                if p.get('method') not in ('corner_motion','corner_track','narrow_motion','narrow_camera'):
                    raise ValueError('Unknown corner estimate')
                supplemental.setdefault(k,[]).append(dict(team=t,box=p.get('box'),number=p.get('number'),
                    xy=[round(p['x'],2),round(p['y'],2),
                                bool(p.get('by_exclusion'))]))
    template = Path(__file__).with_name('review_crossings.html').read_text()
    data = dict(candidates=candidates or {},extra=supplemental,lanes=lanes or {},frames=frames,groups=groups,url=folder.resolve().as_uri(),match=folder.parent.name)
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(template.replace('__DATA__',json.dumps(data).replace('<','\\u003c')))
    return groups


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('original','revised','folder','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--lanes',type=Path)
    p.add_argument('--candidates',type=Path)
    p.add_argument('--extra',type=Path)
    p.add_argument('--windows',type=Path)
    args = p.parse_args()
    candidates = json.loads(args.candidates.read_text()) if args.candidates else {}
    if args.windows:
        for k,rows in json.loads(args.windows.read_text()).items():
            candidates.setdefault(k,[]).extend(rows)
    print(build(json.loads(args.original.read_text()),json.loads(args.revised.read_text()),
                args.folder,args.output,json.loads(args.lanes.read_text()) if args.lanes else None,
                json.loads(args.extra.read_text()) if args.extra else None,
                candidates))
