"""Collect consistent_ids runs into one results JSON and a small HTML page with videos and score tables.

No API calls. Usage:
  .venv/bin/python report_consistent_ids.py --runs RUN [RUN ...] --baselines NAME=DIR ... --out results/x.json --html runs/x/index.html
"""
import argparse
import html
import json
from pathlib import Path

from score_identity import score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="consistent_ids.py run folders")
    p.add_argument("--baselines", nargs="*", default=[], help="NAME=PRED_DIR:REFERENCE scored on the same frames")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--html", type=Path)
    a = p.parse_args()
    report = {"runs": [], "baselines": []}
    for run in a.runs:
        entry = {"run": str(run)}
        for name in ("score.json", "holdout_score.json"):
            if (run / name).exists():
                data = json.loads((run / name).read_text())
                data.pop("wrong_examples", None)
                entry[name[:-5]] = data
        summary = json.loads((run / "predictions_summary.json").read_text())
        entry["seeded_from_bumper_reads"] = summary["seeded_from_bumper_reads"]
        entry["claude_keyframe_names"] = summary["claude_keyframe_names"]
        tracks = json.loads((run / "tracklets.json").read_text())
        entry["detector"] = tracks["weights"]
        boxes = named = 0
        for path in (run / "predictions").glob("f_*.json"):
            robots = json.loads(path.read_text())["robots"]
            boxes += len(robots); named += sum(r["team"] != "unknown" for r in robots)
        entry["full_video_detected_boxes"] = boxes
        entry["full_video_named_boxes"] = named
        entry["videos"] = sorted(str(v) for v in run.glob("*.mp4"))
        report["runs"].append(entry)
    for spec in a.baselines:
        name, rest = spec.split("=", 1)
        pred, ref = rest.split(":")
        frames = {q.name for q in Path(pred).glob("f_*.json")}
        result = score(ref, pred, frames=frames)
        result.pop("per_team")
        report["baselines"].append({"name": name, "predictions": pred, "reference": ref, **result})
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {a.out}")
    if a.html:
        rows = []
        for e in report["runs"]:
            s, h = e.get("score", {}), e.get("holdout_score", {})
            rows.append(f"<tr><td>{html.escape(e['run'])}</td><td>{s.get('correct', '')}</td><td>{s.get('wrong', '')}</td>"
                        f"<td>{s.get('unknown', '')}</td><td>{s.get('missing', '')}</td><td>{s.get('name_switches', '')}</td>"
                        f"<td>{h.get('correct', '')}/{h.get('wrong', '')}/{h.get('unknown', '')}</td></tr>")
        base = "".join(f"<tr><td>{html.escape(b['name'])}</td><td>{b['correct']}</td><td>{b['wrong']}</td><td>{b['unknown']}</td>"
                       f"<td>{b['missing']}</td><td>{b['name_switches']}</td><td></td></tr>" for b in report["baselines"])
        vids = "".join(f"<h3>{html.escape(v)}</h3><video controls width=960 src='/{html.escape(v[len('runs/'):])}'></video>"
                       for e in report["runs"] for v in e["videos"])
        a.html.parent.mkdir(parents=True, exist_ok=True)
        a.html.write_text(f"""<!doctype html><meta charset=utf-8><title>Consistent team identity</title>
<style>body{{font:15px system-ui;margin:24px;max-width:1100px}}td,th{{border:1px solid #ccc;padding:4px 8px}}table{{border-collapse:collapse}}</style>
<h1>Consistent team identity</h1>
<p>Scores against checked references (answer key or reviewed checkpoints). Hold-out = bumper reads hidden one quarter at a time:
correct/wrong/unknown on boxes whose hidden read is an exact roster number.</p>
<table><tr><th>run</th><th>correct</th><th>wrong</th><th>unknown</th><th>missing box</th><th>name switches</th><th>hold-out c/w/u</th></tr>
{''.join(rows)}{base}</table>{vids}""")
        print(f"wrote {a.html}")


if __name__ == "__main__":
    main()
