"""Deterministic autonomous route library from saved 2026 scouting reports."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import re
from statistics import median

from field_calibration import L, W, HUB, HUB_FACE, BUMP_FAR_Y, BUMP_NEAR_Y

from terrain import plan, interpolate, clear
from auto_actions import describe

TICKS = 100
HZ = 5
LANES = ("Left trench", "Left bump", "Hub", "Right bump", "Right trench")


def lane(y):
    return LANES[sum(y >= b for b in (BUMP_FAR_Y, (W-HUB)/2, (W+HUB)/2, BUMP_NEAR_Y))]


def normalize(robot):
    """Own wall at x=0, driver's left at y=0. Keep actual time and missing slots."""
    samples = {}
    for t, x, y in robot["path"]:
        if not (0 <= t < 20 and 0 <= x <= 100 and 0 <= y <= 100):
            continue
        if robot["alliance"] == "red":
            x, y = 100-x, 100-y
        tick = round(t * HZ)
        if tick < TICKS:
            samples[tick] = (round(x*L/100, 1), round(y*W/100, 1))
    # Drop isolated jumps only when the two neighbors agree.
    for i, point in list(samples.items()):
        a, b = samples.get(i-1), samples.get(i+1)
        if a and b and math.dist(a,b) <= 60 and min(math.dist(a,point), math.dist(b,point)) > 50:
            del samples[i]
    grid = [None] * TICKS
    inferred = set()
    jumps = 0
    ticks = sorted(samples)
    for i in ticks:
        grid[i] = samples[i]
    for prev,i in zip(ticks,ticks[1:]):
        a,b = samples[prev],samples[i]
        if i-prev<=3 and math.dist(a,b)>50*(i-prev):
            jumps += 1
        if i-prev>1:
            path = plan(a,b,(i-prev)/HZ,samples.get(prev-1),samples.get(i+1))
            if path:
                for j in range(prev+1,i):
                    grid[j] = interpolate(path,(j-prev)/(i-prev))
                    inferred.add(j)
    return grid, ticks, jumps, inferred


def classify(robot, timeline=None):
    grid, gaps, jumps, inferred = normalize(robot)
    observed = len(gaps)
    actions = describe(grid,inferred,robot["alliance"],timeline,lane,HZ)
    breaks = [i for i in range(1,TICKS) if grid[i] and grid[i-1] and
              (i in inferred or i-1 in inferred) and not clear(grid[i-1],grid[i])]
    starts = [p for i,p in enumerate(grid[:6]) if i not in inferred and p and abs(p[0]-(HUB_FACE-15)) <= 55+20*i]
    start = lane(median(p[1] for p in starts[:3])) if len(starts) >= 2 else "Unknown"
    # Require 3 consecutive samples clear of the hub before changing zones.
    state = None
    visits = returns = 0
    exit_lane = None
    for i in range(2, TICKS):
        block = grid[i-2:i+1]
        if not all(block) or all(k in inferred for k in range(i-2,i+1)):
            continue
        if min(p[0] for p in block) > HUB_FACE + HUB + 6 and state != "neutral":
            visits += 1
            state = "neutral"
            if visits == 1:
                # An exit can only be named with evidence near the crossing.
                for j in range(i-2, max(0,i-13), -1):
                    a, b = grid[j-1:j+1]
                    mid = HUB_FACE + HUB/2
                    if not a or not b or math.dist(a,b)>50:
                        break
                    if a[0] <= mid < b[0]:
                        exit_lane = lane(a[1]+(b[1]-a[1])*(mid-a[0])/(b[0]-a[0]))
                        break
        elif max(p[0] for p in block) < HUB_FACE and state != "home":
            returns += int(state == "neutral")
            state = "home"
    pts = [p for p in grid if p]
    gap = max(b-a-1 for a,b in zip([-1]+gaps, gaps+[TICKS]))
    issues = []
    if observed < 60:
        issues.append("Less than 60% observed")
    if start == "Unknown":
        issues.append("Opening unclear")
    if not gaps or gaps[-1] < TICKS-8:
        issues.append("Finish missing")
    if gap > 15:
        issues.append("Gap over 3 s")
    if jumps:
        issues.append("Position jump")
    if any(p[0] > L/2+50 for p in pts):
        issues.append("Check identity across midfield")
    if not pts:
        kind = "No path"
    elif visits >= 2:
        kind = "Multiple trips"
    elif returns:
        kind = "Out and back"
    elif visits:
        kind = "Neutral zone"
    elif issues:
        kind = "Partial home view"
    elif max(math.dist(pts[0], p) for p in pts) < 30:
        kind = "Limited movement"
    else:
        kind = "Home side"
    return dict(team=robot["team"], alliance=robot["alliance"], start=start, route=kind,
                exit_lane=exit_lane or "Unknown", trips=visits, returns=returns,
                actions=actions, estimated_ticks=sorted(inferred), break_ticks=breaks,
                sequence=" + ".join(a["label"] for a in actions) or kind,
                standard_sequence=" + ".join(a["standard"] for a in actions) or kind,
                observed_pct=observed, max_gap_s=gap/HZ, issues=issues, path=grid)


def similarity(a, b):
    """Compare geometry at the same timestamps. Never align around a missing stretch."""
    if a["start"] != b["start"] or a["route"] != b["route"]:
        return math.inf
    inferred = set(a["estimated_ticks"]) | set(b["estimated_ticks"])
    ds = sorted(math.dist(x,y) for i,(x,y) in enumerate(zip(a["path"], b["path"]))
                if x and y and i not in inferred)
    if len(ds) < 50 or ds[math.ceil(.90*len(ds))-1] > 95:
        return math.inf
    return median(ds)


def group(rows):
    """Deterministic complete-link groups with a real observed representative."""
    clusters = []
    for row in rows:
        row["pattern"] = "Review"
        row["representative"] = False
        if row["issues"]:
            continue
        best = min(((max(similarity(row,b) for b in c), i) for i,c in enumerate(clusters)),
                   default=(math.inf, 0))
        if best[0] <= 48:
            clusters[best[1]].append(row)
        else:
            clusters.append([row])
    clusters.sort(key=lambda c: -len(c))
    for i,c in enumerate(clusters,1):
        ref = min(c, key=lambda a:(sum(similarity(a,b) for b in c), -a["observed_pct"]))
        ref["representative"] = True
        for row in c:
            row["pattern"] = f"P{i}"
            row["median_offset_in"] = round(similarity(row,ref),1)


def library(runs, event=None):
    # Pick one completed attempt per schedule key. Prefer the most recent file.
    files = {}
    for f in runs.glob("*_scout/report.json"):
        m = re.fullmatch(r"(2026[a-z0-9]+)_((?:qm|sf|qf|ef|f)\d+(?:m\d+)?)(?:_retry\d+|[a-z])?_scout", f.parent.name)
        if not m or event and m[1] != event:
            continue
        key = m[1], m[2]
        if key not in files or f.stat().st_mtime_ns > files[key].stat().st_mtime_ns:
            files[key] = f
    teams = defaultdict(list)
    def order(key):
        return key[0], re.match('[a-z]+',key[1])[0], list(map(int,re.findall('[0-9]+',key[1])))
    for (ev,match) in sorted(files,key=order):
        f = files[ev,match]
        try:
            robots = json.loads(f.read_text())["robots"]
            if len(robots) != 6 or len({bot["team"] for bot in robots}) != 6:
                continue
            if any(not isinstance(b["team"], str) or not re.fullmatch(r"[0-9]{1,5}", b["team"])
                   or b["alliance"] not in ("blue", "red") for b in robots):
                continue
            try:
                timeline = json.loads((runs.parent/"matches"/f.parent.name[:-6]/"timeline.json").read_text())
            except (ValueError,OSError):
                timeline = None
            result = [classify(bot,timeline) for bot in robots]
        except (OSError, ValueError, TypeError, KeyError):
            continue
        for row in result:
            row.update(event=ev, match=match.upper(), report=f.parent.name)
            teams[ev, row["team"]].append(row)
    out = []
    for key, rows in sorted(teams.items(), key=lambda kv:(kv[0][0],int(kv[0][1]))):
        group(rows)
        out.extend(rows)
    return out


def page(rows):
    template = Path(__file__).with_name("auto_routes.html").read_text()
    return template.replace("ROUTE_DATA", json.dumps(rows, separators=(",",":")).replace("</","<\\/"))


def export(rows, folder):
    folder.mkdir(exist_ok=True,parents=True)
    (folder/"index.html").write_text(page(rows))
    (folder/"paths.json").write_text(json.dumps(rows))
    with (folder/"routes.csv").open("w",newline="") as f:
        cols = "event match team alliance start route sequence standard_sequence exit_lane trips returns observed_pct max_gap_s pattern representative median_offset_in issues".split()
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row,issues=" | ".join(row["issues"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--event")
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    rows = library(args.runs,args.event)
    export(rows,args.out)
    print(len(rows), "appearances", Counter(x["route"] for x in rows if not x["issues"]))
