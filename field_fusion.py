"""Offline two-view association on synchronized detection samples. Distances in inches."""
import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Point:
    xy: np.ndarray
    color: str
    confidence: float
    sources: str
    reads: tuple = ()


def project(box, matrix):
    x, y, u, v = box
    # Approximate footprint center slightly above the lowest visible bumper pixel.
    q = matrix @ [(x + u) / 2, v - .085 * (u - x), 1]
    if abs(q[2]) < 1e-8:
        return None
    p = q[:2] / q[2]
    if -10 <= p[0] <= 661.2 and -10 <= p[1] <= 327.7:
        return np.clip(p, 0, [651.2, 317.7])


def assign(costs, limit):
    if not costs.size:
        return []
    # A separate unmatched option per row prevents forced outliers stealing matches.
    padded = np.column_stack((costs, np.full((len(costs), len(costs)), limit)))
    return [(i, j) for i, j in zip(*linear_sum_assignment(padded))
            if j < costs.shape[1] and costs[i, j] < limit]


def combine(a, b):
    costs = np.full((len(a), len(b)), np.inf)
    for i, p in enumerate(a):
        for j, q in enumerate(b):
            if p.color == q.color:
                costs[i, j] = np.linalg.norm(p.xy - q.xy)
    pairs = assign(costs, 34)
    result = []
    for i, j in pairs:
        p, q = a[i], b[j]
        xy = (p.xy * p.confidence + q.xy * q.confidence) / (p.confidence + q.confidence)
        result.append(Point(xy, p.color, max(p.confidence, q.confidence), 'both', p.reads + q.reads))
    for side, items in enumerate([a, b]):
        used = {pair[side] for pair in pairs}
        result.extend(p for i, p in enumerate(items) if i not in used)
    return result


def fragments(frames):
    """Link at 5 Hz. Allow one missing sample and limit motion at crossings."""
    tracks, live = [], []
    for t, frame in enumerate(frames):
        live = [s for s in live if t - s[-1][0] <= 2]
        costs = np.full((len(live), len(frame)), np.inf)
        for i, s in enumerate(live):
            k, p = s[-1]
            gap = t - k
            velocity = np.zeros(2)
            if len(s) > 1:
                prev, old = s[-2]
                velocity = (p.xy - old.xy) / (k - prev)
            for j, q in enumerate(frame):
                if p.color != q.color:
                    continue
                delta = q.xy - p.xy
                if np.linalg.norm(delta) <= 40 * gap + 8:
                    costs[i, j] = np.linalg.norm(delta - .65 * gap * velocity) + 9 * (gap - 1)
        pairs = assign(costs, 49)
        for i, j in pairs:
            live[i].append((t, frame[j]))
        used = {j for _, j in pairs}
        for j, p in enumerate(frame):
            if j not in used:
                s = [(t, p)]
                live.append(s)
                tracks.append(s)
    return tracks


def identify(tracks, hidden=None):
    """Propagate nearby OCR within a track, abstaining around conflicting anchors."""
    best = {}
    for index, track in enumerate(tracks):
        anchors = [(t, team) for t, p in track if hidden is None or t // 10 != hidden
                   for team in p.reads]
        if not anchors:
            continue
        for t, p in track:
            near = sorted((abs(t-k), name) for k, name in anchors if abs(t-k) <= 10)
            if not near:
                continue
            distance, name = near[0]
            if any(other != name and d <= min(distance + 3, distance * 2) for d, other in near):
                continue
            key = (t, name)
            rank = (distance, -p.confidence)
            if key not in best or rank < best[key][0]:
                best[key] = (rank, index, p)
    return best


def load(root, sightings, config):
    anchors = {}
    with sightings.open() as f:
        for row in list(csv.reader(f))[1:]:
            t = round((float(row[0]) - config['start']) * 5)
            for side, box in enumerate(row[3:5]):
                if box:
                    anchors[side, t, tuple(json.loads(box))] = row[2]
    views = []
    for side, camera in enumerate(config['cameras']):
        name = camera['name']
        matrix = np.array(camera['matrix'])
        frames = []
        for t, line in enumerate((root / name / 'det.jsonl').read_text().splitlines()):
            frame = []
            for d in json.loads(line):
                x, y, u, v = d['box']
                if any(l <= (x+u)/2 <= r and top <= v <= bottom
                       for l, top, r, bottom in camera.get('exclude', [])):
                    continue
                team = anchors.get((side, t, (x, y, u, v)))
                if not d['color'] or d['share'] < .6 or d['c'] < .35:
                    continue
                xy = project(d['box'], matrix)
                if xy is not None:
                    frame.append(Point(xy, d['color'], d['c'], name, (team,) if team else ()))
            frames.append(frame)
        views.append(frames)
    if len(views) != 2 or len(views[0]) != len(views[1]):
        raise ValueError('Expected two synchronized views with equal sample counts')
    return views


def evaluate(tracks, reference):
    """Hide entire two-second OCR blocks in both views, retaining anonymous detections."""
    checks = {}
    for block in sorted({t // 10 for t, _ in reference}):
        guesses = identify(tracks, block)
        for key, xy in reference.items():
            if key[0] // 10 == block:
                checks[key] = (float(np.linalg.norm(guesses[key][2].xy - xy))
                               if key in guesses else None)
    return checks


def gap_check(views, length, start, path):
    """Mask one camera for 1 or 5 ticks. Remove OCR in the other for the same span."""
    with path.open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['masked_view', 'seconds', 'team', 'single_error_in',
                         'combined_error_in', 'combined_source'])
        for side in range(2):
            primary, helper = views[side], views[1-side]
            for phase in range(5):
                def cut(t):
                    return t // length % 5 == phase

                masked = [[] if cut(t) else frame for t, frame in enumerate(primary)]
                joint = [combine(a, b) for a, b in zip(masked, helper)]
                for t, frame in enumerate(joint):
                    if cut(t):
                        joint[t] = [Point(p.xy, p.color, p.confidence, p.sources) for p in frame]
                tracks = [identify(fragments(frames)) for frames in (masked, joint)]
                for t, frame in enumerate(primary):
                    if not cut(t):
                        continue
                    for p in frame:
                        for team in p.reads:
                            errors = []
                            for track in tracks:
                                position, source = recover(track, t, team, length)
                                errors.append(None if position is None else
                                              round(float(np.linalg.norm(position - p.xy)), 2))
                            writer.writerow([['front', 'phone'][side], round(start+t/5, 2),
                                             team, *errors, source])


def recover(track, t, team, length):
    if (t, team) in track:
        return track[t, team][2].xy, 'camera'
    a = t - t % length - 1
    b = a + length + 1
    left, right = track.get((a, team)), track.get((b, team))
    if left and right:
        x, y = left[2].xy, right[2].xy
        plausible = left[1] == right[1] if length == 1 else np.linalg.norm(x-y) < 240
        if plausible:
            return (x*(b-t) + y*(t-a)) / (b-a), 'interpolation'
    return None, 'missing'


def run(root, sightings, config, output, test_gaps=False):
    a, b = load(root, sightings, config)
    start = config['start']
    keep = lambda t: config['begin'] <= start + t / 5 < config['end']
    reference = defaultdict(list)
    for frames in [a, b]:
        for t, frame in enumerate(frames):
            if not keep(t):
                frames[t] = []
                continue
            for p in frame:
                for team in p.reads:
                    reference[t, team].append(p.xy)
    truth = {k: np.mean(v, axis=0) for k, v in reference.items()}
    output.mkdir(parents=True, exist_ok=True)
    if test_gaps:
        gap_check([a, b], 1, start, output/'occlusions.csv')
        gap_check([a, b], 5, start, output/'blackouts.csv')
    with (output/'tracks.csv').open('w') as f, (output/'checks.csv').open('w') as g:
        writer, audit = csv.writer(f), csv.writer(g)
        writer.writerow(['mode','seconds','team','x_in','y_in','source','anchor_distance_s','fragment'])
        audit.writerow(['mode','seconds','team','distance_in'])
        for name, frames in [('front', a), ('phone', b), ('combined', list(map(combine, a, b)))]:
            tracks = fragments(frames)
            named = identify(tracks)
            for (t, team), ((distance, _), index, p) in sorted(named.items()):
                writer.writerow([name, round(start+t/5, 2), team, *np.round(p.xy, 2),
                                 p.sources, distance/5, index])
            checks = evaluate(tracks, truth)
            for (t, team), distance in sorted(checks.items()):
                audit.writerow([name, round(start+t/5, 2), team,
                                round(distance, 2) if distance is not None else ''])
            print(name, len(named), 'samples, held-out within 30 in:',
                  sum(d is not None and d <= 30 for d in checks.values()),
                  'of', len(checks), 'attempted', sum(d is not None for d in checks.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ['root','sightings','config','output']:
        parser.add_argument(arg, type=Path)
    parser.add_argument('--test-gaps', action='store_true')
    args = parser.parse_args()
    run(args.root, args.sightings, json.loads(args.config.read_text()), args.output, args.test_gaps)
