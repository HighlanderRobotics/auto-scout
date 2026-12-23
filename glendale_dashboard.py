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
    experimental = f"<td>{(r['boxes']+r['window_gain'])/r['slots']:.2%} (+{r['window_gain']})</td>" if 'window_gain' in r else ''
    return f"""<tr><th>{label}</th><td>{r['mapped']/r['slots']:.2%}</td>
<td>+{r['hidden']}</td><td>{r['boxes']/r['slots']:.2%}</td>{experimental}<td>+{r['lane']}</td><td>{r['readable']:,}</td>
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


def camera_comparison(results,folder):
    counts = Counter()
    for r in read(results/'glendale_corner_audit.csv').values():
        counts.update(r)
    with (results/'glendale_velocity_mask.csv').open() as f:
        masks = list(csv.DictReader(f))
    if sorted(int(r['qm']) for r in masks)!=sorted(MATCHES):
        raise ValueError('Incomplete position test')
    changed = sum(int(r['changed']) for r in masks)
    def error(key):
        return sum(float(r[key])*int(r['changed']) for r in masks)/changed
    path = results/'glendale_corner_guard.csv'
    if not path.exists():
        path = results/'glendale_corner_link.csv'
    with path.open() as f:
        checks = [{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]
    lines = []
    for seconds in (1,5):
        subset = [r for r in checks if r['seconds']==seconds]
        if sorted(r['qm'] for r in subset)!=sorted(MATCHES):
            raise ValueError('Incomplete camera test')
        total = Counter()
        for r in subset:
            total.update(r)
        lines.append(f"<p>With {seconds} s of numbers hidden from both views, corner disagreements changed from {total['corner_before_wrong']} to {total['corner_after_wrong']} and main disagreements from {total['main_before_wrong']} to {total['main_after_wrong']}.</p>")
    review = 'QM61-corner.html' if (folder/'QM61-corner.html').is_file() else 'QM61.html'
    return f"""<h2>What did the other camera catch?</h2>
<p>When the main camera lacked the same number, {counts['corner_only_wrong_before']} of {counts['corner_only_reads']:,} corner reads disagreed with the map and {counts['corner_only_miss_before']} had no nearby match. Camera alignment can affect both counts.</p>
<p>The experimental second identity pass is separate from the replay above. See the opening of <a href="{review}">QM61</a> for the disputed path of 6036.</p>
{''.join(lines)}
<h2>How close were the motion estimates?</h2>
<p>In simulated one-second gaps, the velocity pass changed {changed:,} positions. Average distance to the hidden observations on those samples fell from {error('error_before'):.2f} to {error('error_after'):.2f} inches. This adds no detections.</p>"""


def build(results, folder, visual=False):
    rows = list(combine(results))
    if visual:
        visual_comparison(results,rows)
        if (results/'glendale_track_candidates.csv').exists():
            boxes = read(results/'glendale_track_candidates.csv')
            for r in rows:
                b = boxes[r['qm']]
                if (r['boxes']!=b['before'] or r['source_boxes']!=b['source_boxes']
                        or b['after']!=b['before']+b['vh']+b['main']+b['corner']):
                    raise ValueError('Inconsistent candidate counts')
                r.update(boxes=b['after'],rescued=b['after']-b['before'],
                         main_gain=b['vh']+b['main'],corner_gain=b['corner'])
        if (results/'glendale_narrow_camera.csv').exists():
            narrow = read(results/'glendale_narrow_camera.csv')
            for r in rows:
                b = narrow[r['qm']]
                if (b['map_before']!=r['mapped'] or b['source_boxes']!=r['source_boxes']
                        or b['direct_before']!=r['boxes']
                        or b['map_after']!=b['map_before']+b['camera']+b['motion']
                        or not 0<=b['direct_after']-b['direct_before']<=b['camera']):
                    raise ValueError('Inconsistent narrow box results')
                r.update(mapped=b['map_after'],boxes=b['direct_after'],
                         narrow_gain=b['direct_after']-b['direct_before'],
                         narrow_camera=b['camera'],narrow_motion=b['motion'],
                         tested=b['mask34_tested'],within=b['mask34_within'])
        if (results/'glendale_windows.csv').exists():
            windows = read(results/'glendale_windows.csv')
            for r in rows:
                b = windows[r['qm']]
                if (r['boxes']!=b['before'] or b['source_boxes']!=r['source_boxes']
                        or b['after']!=b['before']+b['hits_0'] or b['after']>r['slots']):
                    raise ValueError('Inconsistent window recovery')
                r.update(window_gain=b['hits_0'],marked_gain=b['extra_marked'],center_gain=b['hits_after']-b['hits_before'],unknown_side=b['unknown_side'],
                         shifted_early=b['hits_-200'],shifted_late=b['hits_200'])
        if (results/'glendale_stationary_return.csv').exists():
            stops = read(results/'glendale_stationary_return.csv')
            direct_stops = read(results/'glendale_stop_boxes.csv')
            for r in rows:
                a,b = stops[r['qm']],direct_stops[r['qm']]
                if (r['mapped']!=a['before'] or r['boxes']!=b['before']
                        or a['source_boxes']!=r['source_boxes'] or b['source_boxes']!=r['source_boxes']
                        or a['added']+a['replaced']!=a['stop_box']+a['stop_template']+a['stop_motion']
                        or a['before']+a['added']!=a['after'] or b['before']+b['added']!=b['after']
                        or b['after']+r.get('window_gain',0)>r['slots'] or a['after']>r['slots']):
                    raise ValueError('Inconsistent stationary recovery')
                r.update(mapped=a['after'],boxes=b['after'],stop_added=a['added'],
                         disputed=a['replaced'],stop_candidates=b['added'],no_box=a['no_box'],
                         no_box_within=a['no_box_within'],tested_stops=a['tested_windows'],
                         accepted_stops=a['accepted_windows'])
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
    values['window_header'] = '<th>With experimental<br>boxes</th>' if 'window_gain' in rows[0] else ''
    values['comparison'] = ''
    if visual:
        values['comparison'] = f"""<h2>What did the corner tracks recover?</h2>
<p>Number-confirmed tracks added {t['camera']} camera positions and {t['motion']} motion estimates to the map. The candidate total is unchanged. Choose Recovered corner track in QM57 to inspect team 10166. The identity comparison below was run before this map extension.</p>
<h2>What happens when numbers disappear?</h2>
<p>Adding repeated appearance matches changed disagreements from {t['old_short']} to {t['wrong_after']} for one-second gaps and from {t['old_long']} to {t['new_long']} for five-second gaps. Both tests withheld the same {t['readable']:,} reads in different groups. The table above uses the one-second test.</p>
<p>On its own, the appearance model agreed with {t['visual_agree']:,} readings, disagreed with {t['visual_disagree']} and abstained on {t['abstain']:,}. The camera still saw the robots. These tests hide OCR results only.</p>"""
        if t['stop_added']:
            link = '<a href="QM50-stop.html">QM50 stop replay</a>' if (folder/'QM50-stop.html').is_file() else 'QM50'
            values['comparison'] += f"""<h2>Did 8533 leave the starting area?</h2>
<p>The {link} shows a long stop through a partial obstruction. The revised map adds {t['stop_added']} positions and replaces {t['disputed']} disputed positions. Only {t['stop_candidates']} additional detector boxes count toward direct coverage.</p>
<p>Hiding seven seconds of map positions at a time yielded {t['accepted_stops']} accepted paths in {t['tested_stops']} eligible windows. Most checks reused detector observations. Where no box supported the estimate, {t['no_box_within']} of {t['no_box']} checked positions landed within a meter.</p>"""
        if t['narrow_camera']:
            link = '<a href="QM42-narrow.html">QM42</a>' if (folder/'QM42-narrow.html').is_file() else 'QM42'
            values['comparison'] += f"""<h2>Where was 8033 during auto?</h2>
<p>At 6.2–12.8 seconds in {link}, the corner camera helped recover {t['narrow_camera']} observed positions and {t['narrow_motion']} motion estimates. Only {t['narrow_gain']} detections passed duplicate and capacity checks as new candidates.</p>
<p>When we hid 6.8-second sections of known tracks, {t['within']} of {t['tested']} checked positions on recovered sections landed within one meter of a main-camera observation. We used these matches to develop the method.</p>"""
        if t['rescued']:
            values['comparison'] += f"""<h2>Which detections came back?</h2>
<p>Track guidance recovered {t['main_gain']} main and {t['corner_gain']} corner boxes already included in the candidate total. Open a replay and choose Next recovered box. The pink outline is a detector observation. The team guiding the search is an estimate.</p>"""
        if t['window_gain']:
            values['comparison'] += f"""<h2>What did background comparison add?</h2>
<p>A color and motion check proposed {t['window_gain']} additional boxes. The experimental column includes them. The main candidate count excludes them. In {t['unknown_side']} cases, the original detector supplied no alliance color. The classifier was trained on the other six matches for each replay. Shifting the video test by 40 seconds in either direction yielded {t['shifted_early']} and {t['shifted_late']} additions on the eligible controls.</p>
<p>The {t['marked_gain']} additions on annotated frames yielded {t['center_gain']} additional center matches. Choose Next recovered box to inspect the raw detector and window scores. These scores do not verify identity.</p>"""
        if (results/'glendale_event_gallery.csv').exists():
            gallery = Counter()
            for r in read(results/'glendale_event_gallery.csv').values():
                gallery.update(r)
            link = '<a href="QM69-gallery.html">QM69</a>' if (folder/'QM69-gallery.html').exists() else 'QM69'
            values['comparison'] += f"""<h2>Can other matches help identify robots?</h2>
<p>Comparing each match with the other six yielded {gallery['readable']:,} confident matches to readable crops with {gallery['disagree']} number disagreements. The classifier also identified {gallery['unread']:,} crops without an exact local number. Before any changes, {gallery['unread_wrong_before']} disagreed with the map and {gallery['unread_miss_before']} had no match within one meter.</p>
<p>In {link} at 75.8–77.0 seconds, the experimental labels follow 8533 through a crossing. Team 9772 is inferred by elimination and has an implausible jump at the end. These labels are separate from the primary scores.</p>"""
        if (results/'glendale_corner_link.csv').exists():
            values['comparison'] += camera_comparison(results,folder)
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
