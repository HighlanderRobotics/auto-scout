"""Score independently traced Glendale robot centers at 5 Hz, one to one.

Reference CSV columns qm,frame,team,status,x_in,y_in. Coordinates are field
inches, blue end at x=0 and far sideline at y=0. Require an explicit status
for every team/frame so difficult cases cannot silently disappear.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from math import dist
from pathlib import Path

from scipy.optimize import linear_sum_assignment

from benchmark_crabbots import MATCHES
from coverage_recovery import samples
from terrain import L, W, inches

RADIUS = 1 / .0254


def score_frame(reference, positions):
    visible = [(team, pos) for team, pos in reference.items() if pos is not None]
    predicted = sorted(positions.items())
    result = Counter(visible=len(visible), correct=0, wrong=0, missed=len(visible))
    if not visible or not predicted:
        return result
    # Assignment sees distance only. Forbid sacrificing two valid pairs to
    # improve one distance. Never select a match based on the proposed name.
    costs = [[dist(p, q) for _,q in predicted] for _,p in visible]
    penalty = RADIUS * (len(visible)+1)
    ii,jj = linear_sum_assignment([[d if d <= RADIUS else penalty for d in row]
                                    for row in costs])
    for i,j in zip(ii,jj):
        if costs[i][j] <= RADIUS:
            result['correct' if visible[i][0] == predicted[j][0] else 'wrong'] += 1
            result['missed'] -= 1
    return result


def references(rows):
    refs = defaultdict(dict)
    statuses = Counter()
    for row in rows:
        match, k = int(row['qm']), int(row['frame'])
        team, status = row['team'], row['status']
        if match not in MATCHES or not 0 <= k < 815 or team in refs[match,k]:
            raise ValueError(f'Invalid or duplicate reference {match} {k} {team}')
        if status == 'visible':
            x,y = float(row['x_in']),float(row['y_in'])
            if not (0 <= x <= L and 0 <= y <= W):
                raise ValueError('Out of bounds reference center')
            pos = x,y
        elif status in ('hidden','absent') and not row['x_in'] and not row['y_in']:
            pos = None
        else:
            raise ValueError('Unresolved visibility or inconsistent coordinates')
        refs[match,k][team] = pos
        statuses[status] += 1
    return refs,statuses


def evaluate(folder, rows):
    refs,statuses = references(rows)
    total = Counter()
    for q in MATCHES:
        data = json.loads((folder/f'{q}.json').read_text())
        roster = set(data['roster'])
        if len(roster)!=6 or data['fps']!=5 or len(data['frames'])!=815:
            raise ValueError('Unexpected map sampling or roster')
        grid = samples(data)
        if set(grid)!=roster or len(data['tracks'])!=6:
            raise ValueError('Incomplete or duplicate roster')
        c = Counter()
        for k,frame in enumerate(data['frames']):
            if abs(frame['t']-k/5) > .001 or set(refs[q,k])!=roster:
                raise ValueError(f'Missing reference or alignment error at QM{q} frame {k}')
            positions = {t:inches(p[k]) for t,p in grid.items() if k in p}
            c.update(score_frame(refs[q,k],positions))
        if not c['visible']:
            raise ValueError(f'No visible references for QM{q}')
        print(q,dict(c))
        total.update(c)
    print(dict(statuses),dict(total))
    print(f"Correct {total['correct']/total['visible']:.4%}, wrong {total['wrong']/total['visible']:.4%}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('maps',type=Path)
    p.add_argument('reference',type=Path)
    args = p.parse_args()
    with args.reference.open(newline='') as f:
        evaluate(args.maps,csv.DictReader(f))
