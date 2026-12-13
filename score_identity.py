"""Score team identities against a checked reference: correct / wrong / unknown / missing per visible box.

Usage: .venv/bin/python score_identity.py REFERENCE_DIR PREDICTION_DIR [--out metrics.json]

Both folders hold f_XXXX.json files with {"robots": [{"team", "box", "visible"}]}. Prediction robots
may use team "unknown". Matching is geometry only (one-to-one, IoU >= 0.3), so a wrong name can never
help a box match. "switches" counts, for each reference team, how often the predicted name on that
robot changes between consecutive scored frames (unknown frames are skipped, not counted).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def match(truth, pred, threshold=.3):
    """Maximum-IoU one-to-one matching (Hungarian on -IoU)."""
    if not truth or not pred:
        return {}
    from scipy.optimize import linear_sum_assignment
    cost = np.array([[-iou(t["box"], p["box"]) for p in pred] for t in truth])
    rows, cols = linear_sum_assignment(cost)
    return {r: c for r, c in zip(rows, cols) if -cost[r, c] >= threshold}


def score(reference, predictions, frames=None):
    counts = defaultdict(int)
    history = defaultdict(list)
    per_team = defaultdict(lambda: defaultdict(int))
    for path in sorted(Path(reference).glob("f_*.json")):
        if frames is not None and path.name not in frames:
            continue
        ref = json.loads(path.read_text())
        truth = [r for r in ref["robots"] if r.get("visible", True)]
        pfile = Path(predictions) / path.name
        pred = json.loads(pfile.read_text())["robots"] if pfile.exists() else []
        pred = [p for p in pred if p.get("visible", True)]
        pairs = match(truth, pred)
        counts["frames"] += 1
        for i, t in enumerate(truth):
            counts["reference_boxes"] += 1
            if i not in pairs:
                outcome = "missing"
            else:
                name = str(pred[pairs[i]].get("team", "unknown"))
                outcome = "unknown" if name in ("unknown", "", "None") else ("correct" if name == t["team"] else "wrong")
                if outcome != "unknown":
                    history[t["team"]].append(name)
            counts[outcome] += 1
            per_team[t["team"]][outcome] += 1
        matched = set(pairs.values())
        counts["extra_named_boxes"] += sum(1 for j, p in enumerate(pred) if j not in matched
                                           and str(p.get("team", "unknown")) not in ("unknown", ""))
    switches = sum(sum(a != b for a, b in zip(h, h[1:])) for h in history.values())
    total = counts["reference_boxes"] or 1
    named = counts["correct"] + counts["wrong"]
    return {"frames": counts["frames"], "reference_boxes": counts["reference_boxes"],
            "correct": counts["correct"], "wrong": counts["wrong"], "unknown": counts["unknown"],
            "missing": counts["missing"], "extra_named_boxes": counts["extra_named_boxes"],
            "correct_coverage": round(counts["correct"] / total, 4),
            "accuracy_when_named": round(counts["correct"] / named, 4) if named else None,
            "name_switches": switches,
            "per_team": {k: dict(v) for k, v in sorted(per_team.items())}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = score(a.reference, a.predictions)
    text = json.dumps(result, indent=2)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
