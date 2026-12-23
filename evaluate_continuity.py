"""Audit saved 5 Hz Glendale replays and test recovery on withheld tracker points."""
import csv
import json
import sys
from collections import Counter
from copy import deepcopy
from math import dist
from pathlib import Path

from continuity import repair, samples, weight, start_path
from terrain import L, inches, clear, valid


def masked(data):
    truth = samples(data)
    counts = Counter()
    for offset in (10, 25, 40):
        trial = deepcopy(data)
        hidden = {}
        for track in trial['tracks']:
            team = track['team']
            p = truth[team]
            keep = dict(p)
            for k in range(offset, 800, 45):
                if any(j not in p or weight(p[j]) < 1 for j in range(k-3, k+9)):
                    continue
                for j in range(k, k+6):
                    hidden[team, j] = inches(keep.pop(j))
                x, y = inches(p[k+5])
                x += 225 if x < L/2 else -225
                keep[k+5] = dict(p[k+5], x=x*100/L, bridged=True)
            track['points'] = list(keep.values())
        repair(trial)
        grid = samples(trial)
        counts['hidden'] += len(hidden)
        for (team, k), pos in hidden.items():
            v = grid[team].get(k, {})
            if v.get('method') == 'continuity':
                error = dist(inches(v), pos)
                counts['returned'] += 1
                counts['within_1m'] += error <= 39.37
                counts['over_2m'] += error > 78.74
    return counts


def jumps(grid):
    return sum(dist(inches(p[a]), inches(p[b])) > 36*(b-a)+12
               for p in grid.values() for a, b in zip(sorted(p), sorted(p)[1:]))


def audit(old, new):
    assert old['frames'] == new['frames'] and len(new['frames']) == 815
    before, after = samples(old), samples(new)
    assert set(before) == set(after) == set(new['roster']) and len(after) == 6
    c = Counter(before=sum(map(len, before.values())), after=sum(map(len, after.values())),
                jumps_before=jumps(before), jumps_after=jumps(after))
    for team, points in after.items():
        for k, v in points.items():
            c['auto' if k < 100 else 'pause' if k < 115 else 'teleop'] += 1
            if before[team].get(k) == v:
                continue
            pos = inches(v)
            assert v.get('estimated') and valid(pos)
            assert all(dist(pos, inches(p[k])) >= 22 for t, p in after.items()
                       if t != team and k in p)
            for j in (k-1, k+1):
                if j in points:
                    other = inches(points[j])
                    assert clear(pos, other) and dist(pos, other) <= 36.01
        for k in before[team].keys() - points.keys():
            assert any(r['source'] == team and k in after[r['target']]
                       for r in new['summary']['opening_handoff'])
    c.update(masked(old))
    return c


def openings(root):
    counts = Counter()
    for f in sorted(root.glob('2026cagle_qm*_map/paths.json')):
        d = json.loads(f.read_text())
        if len(d['frames']) != 815 or d['fps'] != 5:
            continue
        counts['maps'] += 1
        for team, points in samples(d).items():
            if any(j not in points or points[j].get('estimated') or points[j].get('bridged')
                   for j in range(8)):
                continue
            coords = [inches(points[j]) for j in range(8)]
            if team in d['roster'][3:]:
                coords = [(L-x, y) for x, y in coords]
            counts['eligible'] += 5
            for v, actual in zip(start_path(coords[5], coords[7], 5), coords):
                error = dist(v, actual)
                counts['tested'] += 1
                counts['within_1m'] += error <= 39.37
                counts['over_2m'] += error > 78.74
    return counts


if __name__ == '__main__':
    base, current, archive = map(Path, sys.argv[1:])
    total = Counter()
    for q in (38, 42, 50, 52, 57, 61, 69):
        row = audit(*(json.loads((folder/f'{q}.json').read_text()) for folder in (base, current)))
        if not total:
            writer = csv.DictWriter(sys.stdout, ['qm', *row], lineterminator='\n')
            writer.writeheader()
        writer.writerow(dict(row, qm=q))
        total.update(row)
    print(total, openings(archive), file=sys.stderr)
