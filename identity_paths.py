"""2D field map from consistent_ids.py names: one path per team, using the existing auto-path viewer.

Projects every named box (bottom center) through the camera calibration, joins each team's points
in time, fills only short bounded gaps (dashed, marked estimated), and renders animation.html,
paths.mp4/gif and a synchronized team_boxes.mp4. No detection, training or API calls.
Usage:
  .venv/bin/python identity_paths.py --match configs/identity_einstein_f1.json --run runs/consistent_ids_einstein_v1 \
      --calibration configs/einstein_final1_camera_v2.json --video einstein_final_1.mp4 --start 5.5 --duration 20 --out runs/my_identity_map
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from camera_shift import frame_matrix

from auto_paths import field_position, load_calibration, render_animation
from consistent_ids import load_match
from terrain import upgrade


# Distinct colors within each alliance (blue shades for blue, warm shades for red).
PALETTE = {"blue": [(70, 150, 255), (0, 215, 215), (175, 120, 255)],
           "red": [(255, 70, 70), (255, 170, 30), (255, 110, 200)]}


AUTO_S = 20.0  # autonomous period length; the viewer's "Show" dropdown can limit playback to it


def robot_center(box, matrix, offset_pct):
    """Project the box's bottom center (the near bumper's floor edge), then move half a robot away from the camera."""
    field = field_position(box, matrix)
    if field is None:
        return None
    return [field[0], round(max(0.0, field[1] - offset_pct), 4)]


def build(cfg, predictions, calibration_path, start, duration, source, center_offset_in=15.0):
    calibration, matrix = load_calibration(calibration_path)
    inches = calibration.get("field_inches", [651.2, 317.7])
    offset_pct = center_offset_in / inches[1] * 100
    frames, points, unknown_ids, out_of_field = [], defaultdict(list), set(), 0
    for path in sorted(Path(predictions).glob("f_*.json")):
        data = json.loads(path.read_text())
        video_s = data["time_s"]
        if not start - 1e-6 <= video_s < start + duration - 1e-6:
            continue
        t = round(video_s - start, 4)
        robots = []
        current = frame_matrix(calibration, matrix, int(path.stem[2:]))
        for r in data["robots"]:
            named = r["team"] != "unknown"
            identifier = f"{r['team']}:{r['track']}" if named else f"u{r['track']}"
            field = robot_center(r["box"], current, offset_pct)
            robots.append({"id": identifier, "box": r["box"], "confidence": r.get("detector_confidence", 1.0), "field": field})
            if not named:
                unknown_ids.add(identifier)
            elif not r.get("visible", True):
                continue
            elif field is None:
                out_of_field += 1
            else:
                points[r["team"]].append({"t": t, "x": field[0], "y": field[1],
                                          "confidence": r.get("detector_confidence", 1.0), "source_id": identifier,
                                          "bridged": bool(r.get("bridged"))})
        frames.append({"t": t, "video_s": video_s, "robots": robots})
    tracks = []
    for team in cfg["teams"]:
        pts = sorted(points.get(team, []), key=lambda p: p["t"])
        if not pts:
            continue
        side = cfg["alliance"][team]
        tracks.append({"id": team, "team": team, "color": list(PALETTE[side][cfg[side].index(team)]),
                       "source_ids": sorted({p["source_id"] for p in pts}),
                       "points": pts})
    return upgrade({
        "title": (f"Autonomous robot paths with consistent team names ({cfg.get('name', 'match')})" if duration <= AUTO_S + 1
                  else f"Robot paths with consistent team names ({cfg.get('name', 'match')})"),
        "duration": duration, "auto_duration": min(AUTO_S, duration), "fps": cfg["fps"], "auto_start_s": start, "source": str(source),
        "calibration": calibration, "max_gap_s": 0.6, "tracks": tracks, "frames": frames,
        "identity_mode": "team", "roster": cfg["teams"],
        "identity_note": "Names from consistent_ids.py (per-match appearance, bumper reads and color, one team per robot). "
                         "Dashed lines and hollow markers are short estimated gaps; longer gaps stay empty.",
        "summary": {"frames": len(frames), "shown_track_ids": len(tracks), "unresolved_track_ids": len(unknown_ids),
                    "out_of_field_observations": out_of_field,
                    "estimated_path_points": sum(bool(p.get("estimated")) for t in tracks for p in t["points"])},
        "limitations": ["Field positions use a seven-landmark hand-picked camera calibration (about 1-6 in fit error); robot centers are estimated 15 in behind the near bumper edge.",
                        "Robots the detector never boxed have no points; boxes over two robots stay unnamed."],
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--match", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True, help="consistent_ids.py run folder with predictions/")
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--video", type=Path, required=True, help="original full-frame source video")
    p.add_argument("--start", type=float, required=True, help="video seconds where the window (autonomous) starts")
    p.add_argument("--duration", type=float, default=20, help="seconds to map; 163 covers auto, the pause and teleop")
    p.add_argument("--predictions-name", default=None,
                   help="predictions folder inside --run; default predictions_bridged (gap_bridge.py) if present, else predictions")
    p.add_argument("--center-offset-in", type=float, default=15.0,
                   help="inches from the near bumper edge (box bottom) to the robot center, away from the camera")
    p.add_argument("--compact", action="store_true", help="Interactive map and coordinates only")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--selective", metavar="MATCH_KEY", help="Search cropped frames for missing robots")
    p.add_argument("--tile-budget", type=int, default=48)
    p.add_argument("--appearance-weights", type=Path, help="Optional CrabBots appearance-v2 state dict")
    p.add_argument("--recover-coverage", action="store_true", help="Re-associate spare boxes and estimate short occlusions")
    p.add_argument("--vh2-weights",type=Path,help="Optional verified vH2 detector for full field replay")
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new output folder")
    cfg = load_match(a.match)
    name = a.predictions_name or ("predictions_bridged" if (a.run / "predictions_bridged").is_dir() else "predictions")
    print(f"using {a.run / name}", flush=True)
    data = build(cfg, a.run / name, a.calibration, a.start, a.duration, a.video, a.center_offset_in)
    if a.selective:
        if abs(a.start-cfg['t0'])>.001 or a.center_offset_in!=15:
            p.error("Selective search needs the original match start and 15-inch center offset")
        from selective_recovery import enhance
        enhance(data,cfg,a.selective,a.tile_budget,a.appearance_weights,run=a.run,
                correct_missing=bool(a.recover_coverage or a.vh2_weights))
    if a.recover_coverage or a.vh2_weights:
        if abs(a.start-cfg['t0'])>.001 or a.center_offset_in!=15:
            p.error("Coverage recovery needs the original start and 15-inch center offset")
        from coverage_recovery import apply_from_run
        apply_from_run(data,cfg,a.run,a.vh2_weights,a.selective)
    a.out.mkdir(parents=True)
    if a.compact:
        data["compact"] = True
        render_animation(data, a.out)
        return
    from render_team_boxes import render_team_boxes
    render_team_boxes(data, a.video, a.out / "team_boxes.mp4")
    data["team_video"] = "team_boxes.mp4"
    render_animation(data, a.out)
    print(f"{len(data['tracks'])}/{len(cfg['teams'])} teams on the map. Open {a.out / 'animation.html'}")


if __name__ == "__main__":
    main()
