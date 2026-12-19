"""Combine measured detector deltas with archived qualification pipeline timings."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median


def deadlines(root,summary):
    rows = list(csv.DictReader(summary.open()))
    def seconds(mode):
        data = [r for r in rows if r['model']==mode]
        return 825*sum(float(r['seconds']) for r in data)/sum(int(r['frames']) for r in data)
    baseline = seconds('local_960')
    delta = {m:seconds(m)-baseline for m in ['vA0_1280','vH2_1280','fusion','rescue_H']}
    events = sorted(json.loads((root/'runs/events/2026cagle.json').read_text()),
                    key=lambda m:m['actual_time'])
    windows = {m['match_number']:n['actual_time']-m['actual_time']
               for m,n in zip(events,events[1:])}
    results = []
    for path in sorted((root/'runs').glob('2026cagle_qm*_map/paths.json')):
        name = path.parent.name[:-4]
        log = root/'logs'/f'app_{name}_event.log'
        if not log.exists():
            continue
        text = log.read_text()
        times = re.findall(r'finished in (\d+) s',text)
        if len(times)!=7:
            continue
        qm = int(re.search(r'qm(\d+)',name)[1])
        base = sum(map(int,times))
        results.append(dict(qm=qm,window_s=windows.get(qm),reused='reusing verified source' in text,
                            logged_s=base,**{m:round(base+t,2) for m,t in delta.items()}))
    assert len({r['qm'] for r in results})==len(results)
    return sorted(results,key=lambda r:r['qm'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','summary','out'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    rows = deadlines(args.root,args.summary)
    normal = [r for r in rows if r['window_s'] and r['window_s']<=900]
    for k in ('logged_s','vA0_1280','vH2_1280','fusion','rescue_H'):
        print(k,median(r[k] for r in rows),sum(r[k]<=r['window_s'] for r in normal),len(normal))
    with args.out.open('w') as out:
        writer=csv.DictWriter(out,rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
