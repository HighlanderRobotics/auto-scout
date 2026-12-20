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


def visual_comparison(results, rows):
    baseline = read(results/'glendale_identity_5s.csv')
    visual = read(results/'glendale_visual_1s.csv')
    stress = read(results/'glendale_visual_5s.csv')
    probe = read(results/'glendale_appearance_probe.csv')
    corner = read(results/'glendale_corner_track.csv')
    for r in rows:
        q = r['qm']
        a,b,c,p = baseline[q],visual[q],stress[q],probe[q]
        for sample in (a,b,c):
            if (any(sample[key]!=r[key] for key in ('source_boxes','readable','unmatched',
                                                   'wrong_before','checked','before'))
                or sample['after']!=sample['before']-sample['fixed']+sample['introduced']
                or sample['agreed']+sample['wrong_after']+sample['unmatched']!=r['readable']):
                raise ValueError(f'Unpaired experiment in QM{q}')
        if p['agree']+p['disagree']+p['abstain']!=r['readable']:
            raise ValueError(f'Inconsistent appearance coverage in QM{q}')
        ctrack = corner[q]
        if (ctrack['before']!=r['mapped'] or ctrack['source_boxes']!=r['source_boxes']
                or ctrack['after']!=r['mapped']+ctrack['sightings']+ctrack['motion']):
            raise ValueError(f'Inconsistent corner recovery in QM{q}')
        r.update(b,mapped=ctrack['after'],camera=ctrack['sightings'],motion=ctrack['motion'],old_short=r['wrong_after'],old_long=a['wrong_after'],
                 new_long=c['wrong_after'],visual_agree=p['agree'],
                 visual_disagree=p['disagree'],abstain=p['abstain'])


def build(results, folder, visual=False):
    rows = list(combine(results))
    if visual:
        visual_comparison(results,rows)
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
    values['comparison'] = ''
    if visual:
        values['comparison'] = f"""<h2>What did the corner tracks recover?</h2>
<p>Number-confirmed tracks added {t['camera']} camera positions and {t['motion']} motion estimates to the map. The candidate total is unchanged. Choose Recovered corner track in QM57 to inspect team 10166. The identity comparison below was run before this map extension.</p>
<h2>What happens when numbers disappear?</h2>
<p>Adding repeated appearance matches changed disagreements from {t['old_short']} to {t['wrong_after']} for one-second gaps and from {t['old_long']} to {t['new_long']} for five-second gaps. Both tests withheld the same {t['readable']:,} reads in different groups. The table above uses the one-second test.</p>
<p>On its own, the appearance model agreed with {t['visual_agree']:,} readings, disagreed with {t['visual_disagree']} and abstained on {t['abstain']:,}. The camera still saw the robots. These tests hide OCR results only.</p>"""
    for k,v in values.items():
        template = template.replace('__'+k+'__',str(v))
    (folder/'index.html').write_text(template)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--results',type=Path,default=Path(__file__).with_name('results'))
    p.add_argument('--visual',action='store_true')
    args = p.parse_args()
    build(args.results,args.folder,args.visual)
