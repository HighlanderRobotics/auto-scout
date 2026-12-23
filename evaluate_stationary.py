"""Measure the risk of filling long gaps when a robot returns to the same place."""
from collections import Counter
from pathlib import Path
from math import dist
import argparse
import json

from coverage_recovery import samples
from terrain import inches


def evaluate(root):
    counts = Counter()
    for i, path in enumerate(sorted(root.glob('2026cagle_qm*_map/paths.json'))):
        data = json.loads(path.read_text())
        if len(data['frames']) != 815:
            continue
        for pts in samples(data).values():
            pos = {k: inches(p) for k, p in pts.items() if not p.get('estimated')
                   and not p.get('bridged') and not str(p.get('source_id')).endswith(':None')}
            for seconds in (6, 10, 15, 20):
                size = seconds * 5
                for left in range(3, 812-size, size):
                    right = left+size
                    ends = [pos.get(left-j) for j in range(3)]+[pos.get(right+j) for j in range(3)]
                    if None in ends or dist(ends[0], ends[3]) > 15:
                        continue
                    still = all(dist(ends[j], ends[j-j%3]) <= 5 for j in range(6))
                    for k in range(left+1, right):
                        if k not in pos:
                            continue
                        estimate = tuple(a+(b-a)*(k-left)/size for a,b in zip(ends[0], ends[3]))
                        for group in (['all', 'still'] if still else ['all']):
                            counts[seconds, group, 'n'] += 1
                            counts[seconds, group, 'hit'] += dist(estimate,pos[k]) <= 39.37
        if i%10 == 0:
            print('Processed',i+1,flush=True)
    print('seconds,group,within_1m,total')
    for duration, group in sorted({(d,g) for d,g,_ in counts}):
        print(duration,group,counts[duration,group,'hit'],counts[duration,group,'n'],sep=',')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    evaluate(parser.parse_args().root)
