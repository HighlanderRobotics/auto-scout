"""Build a local index for the seven replays and blind tracing tool."""
import argparse
import csv
from pathlib import Path
from collections import Counter

from benchmark_crabbots import MATCHES


def read(path):
    with path.open() as f:
        rows = [{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]
    if sorted(r['qm'] for r in rows)!=sorted(MATCHES):
        raise ValueError(f'Incomplete or duplicate matches in {path}')
    return {r['qm']:r for r in rows}


def combine(results):
    maps = read(results/'glendale_parallax_merge.csv')
    fragments = read(results/'glendale_fragments.csv')
    hidden = read(results/'glendale_hidden_start.csv')
    direct = read(results/'glendale_guided_scales.csv')
    lanes = read(results/'glendale_lane_sightings.csv')
    identity = read(results/'glendale_identity.csv')
    for q in MATCHES:
        m,d,i = maps[q],direct[q],identity[q]
        f = fragments[q]
        lane = lanes[q]
        h = hidden[q]
        if not (h['before']==f['after'] and h['after']==h['before']+h['added']
                and h['source_boxes']==m['raw_boxes'] and f['before']==m['after'] and f['source_boxes']==m['raw_boxes']
                and f['after']==f['before']+f['sightings']+f['motion']
                and lane['source_boxes']==m['raw_boxes'] and lane['before']==d['after']
                and m['slots']==lane['slots']==d['slots']==4890 and m['direct']==d['before']
                and m['raw_boxes']==i['source_boxes']
                and i['readable']==i['agreed']+i['wrong_after']+i['unmatched']
                and i['after']==i['before']-i['fixed']+i['introduced']):
            raise ValueError(f'Inconsistent QM{q} scores')
        yield dict(i,slots=m['slots'],mapped=h['after'],hidden=h['added'],boxes=lane['after'],lane=lane['after']-lane['before'])


def row(r, label):
    return f"""<tr><th>{label}</th><td>{r['mapped']/r['slots']:.2%}</td>
<td>+{r['hidden']}</td><td>{r['boxes']/r['slots']:.2%}</td><td>+{r['lane']}</td><td>{r['readable']:,}</td>
<td>{r['wrong_before']} → {r['wrong_after']}</td>
<td>{r['unmatched']}</td><td>{r['intervals']}</td></tr>"""


def build(results, folder):
    rows = list(combine(results))
    total = Counter()
    lines = []
    for r in rows:
        name = f"QM{r['qm']}"
        if not (folder/f'{name}.html').is_file():
            raise FileNotFoundError(name)
        lines.append(row(r,f'<a href="{name}.html">{name}</a>'))
        total.update(r)
    if not (folder/'Trace.html').is_file():
        raise FileNotFoundError('Trace.html')
    t = total
    template = Path(__file__).with_suffix('.html').read_text()
    values = dict(hidden=t['hidden'],conservative=f"{(t['mapped']-t['hidden'])/t['slots']:.2%}",table=''.join(lines),foot=row(t,'All'),slots=f"{t['slots']:,}",
                  mapped=f"{t['mapped']:,}",boxes=f"{t['boxes']:,}",
                  reads=f"{t['readable']:,}",disagree=t['wrong_after'],
                  rate=f"{t['wrong_after']/t['readable']:.2%}",
                  strict=f"{t['checked']:,}",before=t['before'],after=t['after'],
                  fixed=t['fixed'],added=t['introduced'])
    for k,v in values.items():
        template = template.replace('__'+k+'__',str(v))
    (folder/'index.html').write_text(template)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--results',type=Path,default=Path(__file__).with_name('results'))
    args = p.parse_args()
    build(args.results,args.folder)
