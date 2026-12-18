"""A conservative proximity proxy, in seconds relative to the start of auto."""
import collections
import math


def estimate(robots, radius=60, minimum=2):
    # Paths are percentages of field dimensions, already time-aligned at 5 Hz.
    paths = {r["team"]: {round(5*t): (x*6.512, y*3.177) for t, x, y in r["path"]} for r in robots}
    sides = {r["team"]: r["alliance"] for r in robots}
    result = {}
    for team, path in paths.items():
        rivals = [k for k in paths if sides[k] != sides[team]]
        candidates = {}
        seen = full = 0
        for t in range(23, 163):
            ticks = [i for i in range(5*t, 5*t+5) if i in path]
            if len(ticks) < 3:
                continue
            seen += 1
            nearby = []
            covered = 0
            for k in rivals:
                common = [i for i in ticks if i in paths[k]]
                covered += len(common) >= 3
                # Attribute pressure only on the opponent's half. Midfield is ambiguous.
                if sum((path[i][0] if sides[team] == "blue" else 651.2-path[i][0]) > 325.6
                       and math.dist(path[i], paths[k][i]) <= radius for i in common) >= 3:
                    nearby.append(k)
            full += covered == 3
            if len(nearby) == 1:
                candidates[t] = nearby[0]
        spans = []
        for t, target in candidates.items():
            if spans and spans[-1]["end"] == t and spans[-1]["opponent"] == target:
                spans[-1]["end"] += 1
            else:
                spans.append(dict(start=t, end=t+1, opponent=target))
        spans = [s for s in spans if s["end"]-s["start"] >= minimum]
        by_target = collections.Counter()
        for span in spans:
            by_target[span["opponent"]] += span["end"]-span["start"]
        result[team] = dict(seconds=sum(by_target.values()), by_target=dict(by_target),
                            seen=seen, all_opponents_visible=full, intervals=spans)
    return result
