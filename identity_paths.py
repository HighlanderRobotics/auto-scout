"""2D field map from consistent_ids.py names: one path per team, using the existing auto-path viewer.

Projects every named box (bottom center) through the camera calibration, joins each team's points
in time, fills only short bounded gaps (dashed, marked estimated), and renders animation.html,
paths.mp4/gif and a synchronized team_boxes.mp4. No detection, training or API calls.
Usage:
  .venv/bin/python identity_paths.py --match configs/identity_einstein_f1.json --run runs/consistent_ids_einstein_v1 \
      --calibration configs/einstein_final1_camera.json --video einstein_final_1.mp4 --start 5.5 --duration 20 --out runs/my_identity_map
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from auto_paths import field_position, load_calibration, render_animation
from consistent_ids import load_match
from path_stitching import fill_short_gaps


# Distinct colors within each alliance (blue shades for blue, warm shades for red).
PALETTE = {"blue": [(70, 150, 255), (0, 215, 215), (175, 120, 255)],
           "red": [(255, 70, 70), (255, 170, 30), (255, 110, 200)]}


def build(cfg, predictions, calibration_path, start, duration, source):
    calibration, matrix = load_calibration(calibration_path)
    frames, points, unknown_ids, out_of_field = [], defaultdict(list), set(), 0
    for path in sorted(Path(predictions).glob("f_*.json")):
        data = json.loads(path.read_text())
        video_s = data["time_s"]
        if not start - 1e-6 <= video_s < start + duration - 1e-6:
            continue
        t = round(video_s - start, 4)
        robots = []
        for r in data["robots"]:
            named = r["team"] != "unknown"
            identifier = f"{r['team']}:{r['track']}" if named else f"u{r['track']}"
            field = field_position(r["box"], matrix)
            robots.append({"id": identifier, "box": r["box"], "confidence": r.get("detector_confidence", 1.0), "field": field})
            if not named:
                unknown_ids.add(identifier)
            elif field is None:
                out_of_field += 1
            else:
                points[r["team"]].append({"t": t, "x": field[0], "y": field[1],
                                          "confidence": r.get("detector_confidence", 1.0), "source_id": identifier})
        frames.append({"t": t, "video_s": video_s, "robots": robots})
    tracks = []
    for team in cfg["teams"]:
        pts = sorted(points.get(team, []), key=lambda p: p["t"])
        if not pts:
            continue
        side = cfg["alliance"][team]
        tracks.append({"id": team, "team": team, "color": list(PALETTE[side][cfg[side].index(team)]),
                       "source_ids": sorted({p["source_id"] for p in pts}),
                       "points": fill_short_gaps(pts, cfg["fps"])})
    return {
        "title": f"Autonomous robot paths with consistent team names ({cfg.get('name', 'match')})",
        "duration": duration, "fps": cfg["fps"], "auto_start_s": start, "source": str(source),
        "calibration": calibration, "max_gap_s": 0.6, "tracks": tracks, "frames": frames,
        "identity_mode": "team", "roster": cfg["teams"],
        "identity_note": "Names from consistent_ids.py (per-match appearance, bumper reads and color, one team per robot). "
                         "Dashed lines and hollow markers are short estimated gaps; longer gaps stay empty.",
        "summary": {"frames": len(frames), "shown_track_ids": len(tracks), "unresolved_track_ids": len(unknown_ids),
                    "out_of_field_observations": out_of_field,
                    "estimated_path_points": sum(bool(p.get("estimated")) for t in tracks for p in t["points"])},
        "limitations": ["Field positions use the approximate demo calibration; not surveyed coordinates.",
                        "Robots the detector never boxed have no points; boxes over two robots stay unnamed."],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--match", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True, help="consistent_ids.py run folder with predictions/")
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--video", type=Path, required=True, help="original full-frame source video")
    p.add_argument("--start", type=float, required=True, help="video seconds where the window (autonomous) starts")
    p.add_argument("--duration", type=float, default=20)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new output folder")
    cfg = load_match(a.match)
    data = build(cfg, a.run / "predictions", a.calibration, a.start, a.duration, a.video)
    a.out.mkdir(parents=True)
    from render_team_boxes import render_team_boxes
    render_team_boxes(data, a.video, a.out / "team_boxes.mp4")
    data["team_video"] = "team_boxes.mp4"
    render_animation(data, a.out)
    print(f"{len(data['tracks'])}/{len(cfg['teams'])} teams on the map. Open {a.out / 'animation.html'}")


if __name__ == "__main__":
    main()
