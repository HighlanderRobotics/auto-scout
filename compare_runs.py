"""Compare tracking runs against a reference run.

For two local solves over identical detections, including unnamed boxes, use
.venv/bin/python compare_runs.py --local BASE/predictions train NEW/predictions frozen

Usage: .venv/bin/python compare_runs.py track/final opus track/sonnet_final sonnet track/haiku_final haiku
The first folder is the reference. For each frame, each robot box is matched to the reference box of the
same alliance with the most overlap; the names then agree or not. Also prints bumper reads, tokens and cost.
"""
import argparse, glob, itertools, json, sys
from pathlib import Path

TEAMS = {"868": "blue", "2910": "blue", "2046": "blue", "4065": "red", "4414": "red", "1323": "red"}
PRICE = {"opus": (4, 20), "sonnet": (2, 10), "haiku": (1, 5), "haiku55": (0.10, 0.50)}   # $ per million input / output tokens


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def load(folder):
    return {Path(f).name: json.load(open(f)) for f in sorted(glob.glob(f"{folder}/f_*.json"))}


def usage(folder):
    # usage is written by the forward pass; the backward pass copies it
    tin = tout = 0
    for d in load(folder).values():
        tin += d.get("usage", {}).get("in", 0); tout += d.get("usage", {}).get("out", 0)
    return tin, tout


def compare_local(reference, candidate):
    """Report stability for the same input detections. Unknown is an explicit result."""
    if not reference or reference.keys() != candidate.keys():
        raise ValueError("Local comparisons need the same nonempty set of frames")
    counts = dict(same=0, changed_team=0, newly_named=0, newly_unknown=0)
    for frame, data in reference.items():
        before, after = data["robots"], candidate[frame]["robots"]
        if len(before) != len(after):
            raise ValueError(f"Different detection counts in {frame}")
        for a, b in zip(before, after):
            if a["track"] != b["track"] or a["box"] != b["box"]:
                raise ValueError(f"Different input detections in {frame}")
            if a["team"] == b["team"]:
                counts["same"] += 1
            elif a["team"] == "unknown":
                counts["newly_named"] += 1
            elif b["team"] == "unknown":
                counts["newly_unknown"] += 1
            else:
                counts["changed_team"] += 1
    return counts


def main():
    global TEAMS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', action='store_true', help='Compare all local labels on identical detections')
    parser.add_argument('--roster',type=Path,help='JSON mapping team numbers to red/blue for another match')
    parser.add_argument('runs',nargs='+',help='Alternating run folders and price/model labels')
    options=parser.parse_args()
    if len(options.runs)%2:parser.error('Provide folder/model pairs')
    if options.roster:
        roster=json.loads(options.roster.read_text())
        if not isinstance(roster,dict) or not roster or any(not str(k).isdigit() or v not in ('red','blue') for k,v in roster.items()):
            parser.error('Roster must map numeric team strings to red/blue')
        TEAMS=roster
    args = options.runs
    runs = [(args[i], args[i + 1]) for i in range(0, len(args), 2)]
    ref_dir, ref_name = runs[0]
    ref = load(ref_dir)
    if options.local:
        if len(runs) < 2:
            parser.error("Provide a reference and one or more local runs")
        for folder, name in runs[1:]:
            print(json.dumps(dict(reference=ref_name, candidate=name, **compare_local(ref, load(folder)))))
        return
    print(f"{'run':8} {'frames':>6} {'same name as ' + ref_name:>18} {'boxes overlap':>14} {'bumper reads':>13} {'tokens in/out':>16} {'cost $':>7}")
    for folder, name in runs:
        run = load(folder)
        agree = total = overlap = 0
        reads = 0
        for fname, d in run.items():
            reads += sum(r["named_by"] == "bumper_number" for r in d["robots"])
            if fname not in ref:
                continue
            for alliance in ("blue", "red"):
                mine = [r for r in d["robots"] if TEAMS[r["team"]] == alliance and r["visible"]]
                theirs = [r for r in ref[fname]["robots"] if TEAMS[r["team"]] == alliance and r["visible"]]
                if not mine or not theirs:
                    continue
                k = min(len(mine), len(theirs))
                best = max(itertools.permutations(theirs, k), key=lambda p: sum(iou(m["box"], t["box"]) for m, t in zip(mine, p)))
                for m, t in zip(mine, best):
                    total += 1
                    if iou(m["box"], t["box"]) >= 0.3:
                        overlap += 1
                        agree += m["team"] == t["team"]
        tin, tout = usage(folder)
        pin, pout = PRICE[name]
        cost = tin * pin / 1e6 + tout * pout / 1e6
        pct = f"{100 * agree / overlap:.0f}%" if overlap else "-"
        print(f"{name:8} {len(run):6} {pct:>18} {f'{100 * overlap / max(total, 1):.0f}%':>14} {reads:13} {f'{tin}/{tout}':>16} {cost:7.2f}")


if __name__ == "__main__":
    main()
