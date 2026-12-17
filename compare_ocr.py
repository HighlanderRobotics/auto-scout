"""Compare the local text readers (ocr_reader.py: apple vs rapid). No API calls.

  bumpers  Cut the 179 checked robot crops (annotations/norcal_identity_v2/reviewed_v2.jsonl) from their
           source videos the way consistent_ids.py does, read them with each reader and score the team
           numbers read against the checked label.
  overlay  Read the overlay band of scouted matches (matches/NAME) with each reader and compare the parsed
           clock, scores and team numbers with the match's roster and with each other.

  .venv/bin/python -u compare_ocr.py bumpers --out runs/ocr_compare_v1
  .venv/bin/python -u compare_ocr.py overlay --out runs/ocr_compare_v1 --match norcal_qm3 2026cagle_qm37
"""
import argparse
import json
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

import cv2

import ocr_reader

ROOT = Path(__file__).resolve().parent
REVIEWED = ROOT / "annotations/norcal_identity_v2/reviewed_v2.jsonl"
VIDEOS = {
    "2026cancmp_qm3": "datasets/focus_MQZ4Yrw86uQ/source.mp4",
    "2026cancmp_qm11": "datasets/norcal_identity_pool_v1/qm11/source.mp4",
    "2026cancmp_qm13": "datasets/norcal_identity_pool_v1/qm13/source.mp4",
}
THRESHOLDS = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def timed(fn, *args):
    start = time.time()
    out = fn(*args)
    return out, time.time() - start


# ------------------------------------------------------------------------------ bumpers

def cut_bumper_crops(rows, crops):
    """Same crop as consistent_ids.stage_evidence: 5% pad, enlarged to 1000 px (at most 4x)."""
    crops.mkdir(parents=True, exist_ok=True)
    caps = {}
    for i, r in enumerate(rows):
        name = f"c{i:03d}.jpg"
        r["crop"] = name
        if (crops / name).exists():
            continue
        cap = caps.setdefault(r["match"], cv2.VideoCapture(str(ROOT / VIDEOS[r["match"]])))
        cap.set(cv2.CAP_PROP_POS_MSEC, r["video_s"] * 1000)
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"Could not read {r['match']} at {r['video_s']} s")
        x1, y1, x2, y2 = r["full_frame_box"]
        px, py = (x2 - x1) * 0.05, (y2 - y1) * 0.05
        h, w = frame.shape[:2]
        crop = frame[max(0, int(y1 - py)):min(h, int(y2 + py)), max(0, int(x1 - px)):min(w, int(x2 + px))]
        scale = min(4, 1000 / max(crop.shape[:2]))
        cv2.imwrite(str(crops / name), cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
    log(f"{len(rows)} crops in {crops}")


def score_bumpers(rows, reads, cutoff):
    """Per crop, only reads that are a team in the match count (the identity solver ignores the rest)."""
    s = Counter()
    for r in rows:
        teams = {x["team"] for x in reads.get(r["crop"], []) if x["confidence"] >= cutoff and x["team"] in r["current_roster"]}
        if r["label"] == "unknown":
            s["unknown_crops"] += 1
            s["unknown_with_team_read"] += bool(teams)
            continue
        s["checked_crops"] += 1
        right, wrong = r["label"] in teams, teams - {r["label"]}
        s["right"] += right
        s["wrong"] += bool(wrong)
        s["right_only"] += right and not wrong
        s["no_read"] += not teams
    s["right_rate"] = round(s["right"] / s["checked_crops"], 3)
    s["wrong_rate"] = round(s["wrong"] / s["checked_crops"], 3)
    return dict(s)


def bumpers(a):
    out = Path(a.out)
    rows = [json.loads(line) for line in REVIEWED.open()]
    cut_bumper_crops(rows, out / "bumper_crops")
    report = {"crops": len(rows), "checked": sum(r["label"] != "unknown" for r in rows), "readers": {}}
    per_crop = {r["crop"]: {"match": r["match"], "video_s": r["video_s"], "label": r["label"]} for r in rows}
    for reader in a.readers:
        log(f"bumpers: reading {len(rows)} crops with {reader}")
        found, seconds = timed(ocr_reader.read_team_numbers, out / "bumper_crops", reader)
        reads = {}
        for x in found:
            reads.setdefault(x["file"], []).append(x)
        for crop, info in per_crop.items():
            info[reader] = [(x["team"], round(x["confidence"], 3)) for x in reads.get(crop, [])]
        report["readers"][reader] = {
            "seconds": round(seconds, 1), "crops_per_s": round(len(rows) / seconds, 2),
            "by_cutoff": {str(c): score_bumpers(rows, reads, c) for c in THRESHOLDS},
        }
        log(f"bumpers {reader}: {json.dumps(report['readers'][reader]['by_cutoff']['0.0'])} in {seconds:.0f} s")
    (out / "bumper_reads.json").write_text(json.dumps(per_crop, indent=1))
    merge(out / "summary.json", "bumpers", report)


# ------------------------------------------------------------------------------ overlay

def overlay(a):
    import scout_match
    out = Path(a.out)
    report = {}
    for name in a.match:
        d = ROOT / "matches" / name
        roster = json.loads((d / "match.json").read_text())
        crops = out / f"overlay_{name}"
        if not crops.exists():
            crops.mkdir(parents=True)
            subprocess.run([scout_match.ffmpeg(), "-v", "error", "-y", "-i", str(d / "video.mp4"), "-vf",
                            f"fps={a.fps},scale=1920:1080,crop=1120:230:400:0", "-q:v", "3", str(crops / "o_%05d.jpg")], check=True)
        n = len(list(crops.glob("*.jpg")))
        parsed = {}
        report[name] = {"images": n, "readers": {}}
        for reader in a.readers:
            log(f"overlay {name}: reading {n} images with {reader}")
            start = time.time()
            rows = {row["file"]: scout_match.parse_tokens(row["tokens"])
                    for row in ocr_reader.read_overlay_tokens(crops, 400, 0, reader)}
            seconds = time.time() - start
            parsed[reader] = rows
            timeline = sorted((int(f[2:7]) - 1) / a.fps for f in rows)
            coarse = scout_match.find_auto_start([(t, rows[f"o_{int(t * a.fps) + 1:05d}.jpg"], []) for t in timeline])
            report[name]["readers"][reader] = {"seconds": round(seconds, 1), "images_per_s": round(n / seconds, 2),
                                               "coarse_auto_start": coarse, "app_auto_start": roster.get("auto_start"),
                                               **score_overlay(rows, roster)}
            log(f"overlay {name} {reader}: {json.dumps(report[name]['readers'][reader])}")
        if len(parsed) == 2:
            report[name]["agreement"] = agreement(*parsed.values())
        (out / f"overlay_{name}.json").write_text(json.dumps(parsed, indent=1, sort_keys=True))
    merge(out / "summary.json", "overlay", report)


def roster_teams(roster):
    teams = {"blue": set(), "red": set()}
    for key in ("blue", "red"):
        for t in roster.get(key) or roster.get("teams", {}).get(key, []):
            teams[key].add(str(t))
    return teams


def score_overlay(rows, roster):
    teams = roster_teams(roster)
    s = Counter(images=len(rows))
    for p in rows.values():
        s["clock_read"] += p["clock"] is not None
        s["both_scores_read"] += p["blue_score"] is not None and p["red_score"] is not None
        for side in ("blue", "red"):
            got = {str(t) for t in p[side]}
            s[f"{side}_teams_read"] += len(got & teams[side])
            s[f"{side}_teams_wrong"] += len(got - teams[side])
        s["frames_all_six_teams"] += all({str(t) for t in p[side]} >= teams[side] for side in ("blue", "red")) and bool(teams["blue"])
    return dict(s)


def agreement(a, b):
    """How often both readers parse the same value, over images where at least one read it."""
    out = {}
    for key in ("clock", "blue_score", "red_score", "blue", "red"):
        both = [(a[f][key], b[f][key]) for f in a if f in b and (a[f][key] not in (None, []) or b[f][key] not in (None, []))]
        out[key] = {"images": len(both), "same": sum(x == y for x, y in both),
                    "only_first": sum(y in (None, []) for x, y in both), "only_second": sum(x in (None, []) for x, y in both)}
    return out


def merge(path, key, value):
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = value
    path.write_text(json.dumps(data, indent=1))
    log(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("bumpers", "overlay"))
    ap.add_argument("--out", default="runs/ocr_compare_v1")
    ap.add_argument("--readers", nargs="+", default=list(ocr_reader.READERS), choices=ocr_reader.READERS)
    ap.add_argument("--match", nargs="+", default=["norcal_qm3"])
    ap.add_argument("--fps", type=float, default=1.0)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    {"bumpers": bumpers, "overlay": overlay}[a.kind](a)
