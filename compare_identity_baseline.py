"""Convert a team_paths.py paths.json (older local pipeline) to answer-key frame files for score_identity.py.

Only observed (non-estimated) boxes are exported; unnamed tracker boxes become "unknown", so the
older and newer methods are scored on the same frames with the same rules.
Usage: .venv/bin/python compare_identity_baseline.py PATHS_JSON --out DIR [--reference track/final]
"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=Path("track/final"))
    a = p.parse_args()
    data = json.loads(a.paths.read_text())
    mapping = {i: t["team"] for t in data["tracks"] for i in t.get("source_ids", [])}
    frames = {round(f["video_s"] * 1000): f for f in data["frames"]}
    a.out.mkdir(parents=True, exist_ok=False)
    written = 0
    for ref in sorted(a.reference.glob("f_*.json")):
        t = json.loads(ref.read_text())["time_s"]
        frame = frames.get(round(t * 1000))
        if frame is None:
            continue
        robots = [{"team": mapping.get(r["id"], "unknown"), "box": r["box"], "visible": True} for r in frame["robots"]]
        (a.out / ref.name).write_text(json.dumps({"time_s": t, "robots": robots}))
        written += 1
    print(f"wrote {written} frames to {a.out}")


if __name__ == "__main__":
    main()
