"""Full-match check without an answer key: hide every bumper read in one time block, solve, and score
the names on boxes whose hidden bumper read is an exact high-confidence roster number.

This measures whether identities carry across the match from evidence elsewhere. Only teams whose
bumpers Vision can read are tested, and a read can itself be wrong, so treat it as a strong proxy.
Usage: .venv/bin/python evaluate_identity_holdout.py --match CFG --run RUN_DIR [--blocks 4] [--min-conf 0.8]
"""
import argparse
import contextlib
import io
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

from consistent_ids import load_match
from identity_solver import solve


def windows(start, end, blocks):
    """Inclusive solver windows. Each timestamp belongs to exactly one block."""
    if blocks < 1 or end < start:
        raise ValueError("Invalid holdout bounds")
    width = (end - start) / blocks
    for b in range(blocks):
        right = end if b == blocks - 1 else math.nextafter(start + (b + 1) * width, -math.inf)
        yield [start + b * width, right]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--match", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--min-conf", type=float, default=0.8)
    p.add_argument("--keyframes", type=Path)
    a = p.parse_args()
    cfg = load_match(a.match)
    tracks = json.loads((a.run / "tracklets.json").read_text())
    evidence = json.loads((a.run / "evidence.json").read_text())
    t0, t1 = tracks["frames"][0]["t"], tracks["frames"][-1]["t"]
    total, rows = Counter(), []
    for b, window in enumerate(windows(t0, t1, a.blocks)):
        with tempfile.TemporaryDirectory(prefix="holdout_", dir=a.run) as temp:
            name = str(Path(temp).resolve() / "predictions")
            with contextlib.redirect_stdout(io.StringIO()):
                folder = solve(cfg, a.run, tracks, a.keyframes, params={"hide_reads": window}, predictions_name=name)
            counts = Counter()
            hidden = {}
            for row in evidence:
                if row["kind"] == "ocr" and row["text"] in cfg["alliance"] and row["confidence"] >= a.min_conf:
                    frame = tracks["frames"][row["fi"]]
                    if window[0] <= frame["t"] <= window[1]:
                        hidden.setdefault((row["fi"], row["ri"]), set()).add(row["text"])
            # A crop with conflicting roster numbers is not a usable identity reference.
            hidden = {key: next(iter(teams)) for key, teams in hidden.items() if len(teams) == 1}
            for (fi, ri), team in hidden.items():
                pred = json.loads((folder / (tracks["frames"][fi]["frame"][:-4] + ".json")).read_text())["robots"][ri]["team"]
                counts["correct" if pred == team else "unknown" if pred == "unknown" else "wrong"] += 1
                if pred not in (team, "unknown"):
                    rows.append({"t": tracks["frames"][fi]["t"], "read": team, "predicted": pred})
            total.update(counts)
            print(f"block {b + 1}: {window[0]:.1f}-{window[1]:.1f}s hidden exact reads {len(hidden)}: {dict(counts)}", flush=True)
    result = {"blocks": a.blocks, "min_conf": a.min_conf, **total, "wrong_examples": rows[:30]}
    (a.run / "holdout_score.json").write_text(json.dumps(result, indent=1) + "\n")
    print("total", dict(total))


if __name__ == "__main__":
    main()
