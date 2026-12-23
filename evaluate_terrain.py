"""Mask complete 5 Hz intervals and measure midpoint error against saved tracking."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median, quantiles

from auto_routes import library
from terrain import clear, inches, interpolate, plan, upgrade


def evaluate(runs, event):
    matches = sorted({r["report"][:-6] for r in library(runs,event)})
    counts = Counter()
    errors = {s:[] for s in (1,2,4)}
    for n,name in enumerate(matches):
        file = runs / (name+"_map") / "paths.json"
        if not file.exists():
            continue
        data = upgrade(json.loads(file.read_text()))
        if data["fps"] != 5 or not data.get("terrain_version"):
            continue
        counts["matches"] += 1
        for track in data["tracks"]:
            raw = {}
            pts = track["points"]
            for p in pts:
                if p.get("estimated"):
                    counts[p["method"]] += 1
                else:
                    raw[round(p["t"]*5)] = inches(p)
            for a,b in zip(pts,pts[1:]):
                if a.get("estimated") or b.get("estimated"):
                    if not clear(inches(a),inches(b)):
                        raise ValueError(f"Obstacle crossing in {name} at {a['t']}")
            for seconds,arr in errors.items():
                k = 5*seconds
                for i in range(0, min(795,round(data["duration"]*5))-k, k):
                    if any(j not in raw for j in range(i,i+k+1)):
                        continue
                    counts[seconds] += 1
                    path = plan(raw[i],raw[i+k],seconds,raw.get(i-1),raw.get(i+k+1))
                    if path:
                        j = k//2
                        arr.append(math.dist(raw[i+j],interpolate(path,j/k)))
        if n%10==0:
            print(name,counts,flush=True)
    print(counts)
    for seconds,arr in errors.items():
        if len(arr)>=2:
            print(f"{seconds}s accepted {len(arr)}/{counts[seconds]}, "
                  f"median {median(arr):.1f} in, P90 {quantiles(arr,n=10)[8]:.1f} in")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=Path("runs"))
    parser.add_argument("--event",required=True)
    args = parser.parse_args()
    evaluate(args.runs,args.event)
