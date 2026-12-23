"""Compare complete extended maps before and after enabling lower cameras."""
import argparse
import csv
import json
from collections import Counter
from copy import deepcopy
from math import dist
from pathlib import Path

from benchmark_crabbots import MATCHES
from compare_runs import compare_local
from coverage_recovery import samples
from evaluate_selective import snapshot
from lane_camera import extract, recover
from terrain import inches


def compare(before, after):
    """Verify earlier points and raw IDs, then count only new samples."""
    comparison = compare_local(snapshot(before),snapshot(after))
    if any(n for key,n in comparison.items() if key!='same'):
        raise ValueError('Raw detections changed')
    a,b = samples(before),samples(after)
    counts = Counter()
    for team in a:
        if any(b[team].get(k)!=p for k,p in a[team].items()):
            raise ValueError('An existing position changed')
        for k,p in b[team].items():
            if k not in a[team]:
                if p['method'] not in ('lane_camera','lane_motion') or not p['estimated']:
                    raise ValueError('Unmarked new position')
                counts[p['method']]+=1
            counts['auto' if k<100 else 'pause' if k<115 else 'teleop']+=1
    return dict(original_boxes=comparison['same'],before=sum(map(len,a.values())),
                after=sum(map(len,b.values())),side=counts['lane_camera'],
                motion=counts['lane_motion'],auto=counts['auto'],pause=counts['pause'],
                teleop=counts['teleop'])


def mask_test(data,rows):
    """Hide simultaneous 5.2-second windows, retaining source images.

    Fit each camera from the remaining points only. This does not transfer
    camera history. Exclude earlier estimates and bridges from the answer key.
    """
    truth = samples(data)
    errors = []
    for j in range(3):
        masked = deepcopy(data)
        for track in masked['tracks']:
            track['points'] = [p for p in track['points']
                               if not 2<=round(p['t']*5)%90-j*30<28]
        recover(masked,rows)
        for team,pts in samples(masked).items():
            for k,p in pts.items():
                if p.get('method') not in ('lane_camera','lane_motion'):
                    continue
                ref = truth[team].get(k)
                if ref and not ref.get('estimated') and not ref.get('bridged'):
                    errors.append(dist(inches(ref),inches(p)))
    return dict(recovered_named=len(errors),within_1m=sum(e<=39.37 for e in errors),
                over_2m=sum(e>78.74 for e in errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','lanes','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--frames',type=Path,help='Enable the masked position check')
    args = parser.parse_args()
    with args.out.open('x') as f:
        for i,q in enumerate(MATCHES):
            before = json.loads((args.baseline/f'{q}.json').read_text())
            after = json.loads((args.lanes/f'{q}.json').read_text())
            row = dict(qm=q,**compare(before,after))
            if args.frames:
                rows = extract(args.frames/f'2026cagle_qm{q}/frames',len(before['frames']))
                if not rows:
                    raise ValueError('Expected split broadcast')
                row.update(mask_test(before,rows))
            if not i:
                writer = csv.DictWriter(f,row.keys(),lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row,flush=True)


if __name__=='__main__':
    main()
