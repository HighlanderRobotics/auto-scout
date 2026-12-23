"""Set up any REBUILT match video for scouting: download, read the overlay, find auto, cut frames.

  .venv/bin/python -u scout_match.py prepare --name norcal_qm3 --source https://www.youtube.com/watch?v=MQZ4Yrw86uQ
  .venv/bin/python -u scout_match.py prepare --name my_match --source path/to/video.mp4

Writes matches/NAME/: video.mp4, overlay.jsonl (every overlay text token, 1 per second),
timeline.json (clock and scores per second), frames/ (5 fps from the start of auto, 1920x1080) and
match.json (title, auto start, the six team numbers read from the overlay). Then calibrate the camera
(field_calibration.py, or the app) and run `scout_match.py config` to write the match config the
naming pipeline reads. Local only: local_ocr reads the overlay; no API calls.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MATCHES = ROOT / "matches"
CENTER_X = 960
AUTO_S, PAUSE_S, TELEOP_S = 20, 3, 140
MATCH_S = AUTO_S + PAUSE_S + TELEOP_S
FPS = 5
DEFAULT_WEIGHTS = ["runs/temporal_multicamera_v1/weights/best.pt", "runs/local_robot_v1/weights/best.pt"]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg not found: brew install ffmpeg (or pip install imageio-ffmpeg)")


def ffprobe_duration(video):
    out = subprocess.run([ffmpeg(), "-i", str(video)], capture_output=True, text=True).stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else None


# ------------------------------------------------------------------ overlay parsing

def parse_clock(t):
    m = re.fullmatch(r"\s*(\d):(\d\d)\s*", t)
    return int(m[1]) * 60 + int(m[2]) if m else None


def parse_tokens(tokens):
    """One overlay frame -> clock seconds, scores, team numbers per side, title."""
    out = {"clock": None, "blue_score": None, "red_score": None, "blue": [], "red": [], "title": None}
    teams = []
    for k in tokens:
        t, x, y, h = k["t"].strip(), k["x"], k["y"], k["h"]
        dx = x - CENTER_X
        if y > 230:
            continue
        clock = parse_clock(t)
        if clock is not None and abs(dx) < 120:
            out["clock"] = clock
            continue
        if re.fullmatch(r"\d{1,3}", t) and 50 < abs(dx) < 230 and (
                h > 28 or (100 <= abs(dx) <= 140 and 85 <= y <= 110 and h >= 22)):
            out["blue_score" if dx < 0 else "red_score"] = int(t)
            continue
        if abs(dx) < 260 and y < 60 and len(t) > 4 and not re.fullmatch(r"[\d\s/]+", t):
            out["title"] = t
            continue
        # Team rows sit under the title row and beside the scores; logos add stray letters or digits.
        if "/" in t or h > 32 or y < 70 or not 175 < abs(dx) < 540:
            continue
        for m in re.finditer(r"(?<!\d)(\d{2,5})(?!\d)", t):
            teams.append((x + (m.start() - len(t) / 2) * 4, y, m[1]))
    for side in ("blue", "red"):
        row = sorted((x, n) for x, y, n in teams if (x < CENTER_X) == (side == "blue"))
        # A number read twice (RapidOCR sometimes also reads a small team mark beside the name) counts once.
        row = [(x, n) for i, (x, n) in enumerate(row) if n not in {m for _, m in row[:i]}]
        if len(row) == 3:
            out[side] = [n for _, n in row]
    return out


def read_overlay(video, workdir, fps=1.0, start=None, duration=None, tag="o"):
    """Cut the overlay band at `fps`, OCR it, return [(t, parsed, tokens)]."""
    crops = workdir / f"overlay_{tag}"
    if crops.exists():
        shutil.rmtree(crops)
    crops.mkdir(parents=True)
    cmd = [ffmpeg(), "-v", "error", "-y"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(video)]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vf", f"fps={fps},scale=1920:1080,crop=1120:230:400:0", "-q:v", "3", str(crops / "o_%05d.jpg")]
    if start is None and duration is None and fps == 1.0 and tag == "o":
        from lovat_ocr import shared_overlay
        shared_overlay(cmd, Path(video), workdir)
    else:
        subprocess.run(cmd, check=True)
    n = len(list(crops.glob("*.jpg")))
    import local_ocr
    log(f"reading the overlay in {n} images with {local_ocr.backend()}")
    rows, last = [], time.time()
    for d in local_ocr.read_tokens(crops, 400, 0):
        i = int(d["file"][2:7]) - 1
        t = (start or 0) + i / fps
        rows.append((round(t, 3), parse_tokens(d["tokens"]), d["tokens"]))
        if time.time() - last > 20:
            log(f"overlay {len(rows)}/{n}")
            last = time.time()
    shutil.rmtree(crops)
    return sorted(rows, key=lambda r: r[0])


def missing_scoreboard(rows):
    """End cards may carry the title even when gameplay has no overlay."""
    return len(rows) >= 15 and not any(
        p.get("clock") is not None or
        (p.get("blue_score") is not None and p.get("red_score") is not None)
        or len(p.get("blue", [])) == len(p.get("red", [])) == 3
        for _, p, _ in rows)


def find_auto_start(rows):
    """Auto starts 1 s before the clock first shows 0:19 (it shows 0:20 until 19 s remain),
    in the first run where the clock counts down from 0:20 and later shows teleop time."""
    clocks = [(t, p["clock"]) for t, p, _ in rows if p["clock"] is not None]
    for i, (t, c) in enumerate(clocks):
        if c != 19:
            continue
        later = [c2 for t2, c2 in clocks if t < t2 < t + 12]
        if later and all(c2 <= 19 for c2 in later) and min(later) <= 12:
            return t - 1.0
    return None


# ------------------------------------------------------------------ prepare

def download(source, target):
    if re.match(r"https?://", source):
        match = re.fullmatch(r"https://www\.youtube\.com/watch\?v=([A-Za-z0-9_-]{11})", source)
        if match and not target.exists():
            staged = ROOT / "runs" / "event-downloads" / (match[1] + ".mp4")
            if staged.is_file() and not staged.is_symlink() and (ffprobe_duration(staged) or 0) > 0:
                log(f"using staged video {staged.name}")
                staged.replace(target)
                return

        cmd = [sys.executable, "-m", "yt_dlp", "-f",
               "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]",
               "--merge-output-format", "mp4", "--ffmpeg-location", ffmpeg(), "--no-playlist",
               "--socket-timeout", "25", "--retries", "3", "--fragment-retries", "3",
               "--retry-sleep", "http:exp=2:15", "--newline", "-o", str(target), source]
        for attempt in range(2):
            log(f"downloading {source}")
            transient = auth = False
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace") as proc:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    transient |= bool(re.search(r"HTTP Error (403|408|5\d\d)|timed out|connection reset|incomplete read", line, re.I))
                    auth |= "sign in" in line.lower()
            if not proc.returncode:
                return
            if auth or not transient or attempt:
                raise subprocess.CalledProcessError(proc.returncode, cmd)
            log("Transfer interrupted. Refreshing video URL in 20 seconds.")
            time.sleep(20)
    else:
        src = Path(source).expanduser().resolve()
        if not src.is_file():
            raise SystemExit(f"Video not found: {src}")
        log(f"copying {src.name}")
        shutil.copy2(src, target)


def prepare(name, source, frames_only=False):
    d = MATCHES / name
    d.mkdir(parents=True, exist_ok=True)
    video = d / "video.mp4"
    if not video.exists():
        # Only reuse our own earlier attempt with identical recorded provenance.
        key = re.fullmatch(r"(2026[a-z0-9]+_\w+?)_retry\d+", name)
        if key and source.startswith("https://www.youtube.com/watch?v="):
            for prev in [MATCHES / key[1], *sorted(MATCHES.glob(key[1] + "_retry[0-9]*"))]:
                old = prev / "video.mp4"
                info = prev / "match.json"
                if prev.is_symlink() or not old.is_file() or old.is_symlink() or not info.is_file():
                    continue
                try:
                    meta = json.loads(info.read_text())
                    if (meta.get("source") == source and meta.get("name") == prev.name
                            and (ffprobe_duration(old) or 0) >= MATCH_S):
                        log(f"reusing verified source from {prev.name}")
                        shutil.copy2(old, video)
                        break
                except (ValueError, AttributeError):
                    continue
        if not video.exists():
            download(source, video)
    duration = ffprobe_duration(video)
    if not duration:
        raise SystemExit("Unreadable video. Choose a complete recording that plays in a video player.")
    log(f"video is {duration:.0f} s")

    timeline_path = d / "timeline.json"
    if timeline_path.exists():
        timeline = json.loads(timeline_path.read_text())
    else:
        rows = read_overlay(video, d, fps=1.0)
        with (d / "overlay.jsonl").open("w") as f:
            for t, _, tokens in rows:
                f.write(json.dumps({"t": t, "tokens": tokens}) + "\n")
        coarse = find_auto_start(rows)
        if coarse is None:
            if missing_scoreboard(rows):
                raise SystemExit("Missing scoreboard. No readable game clock, score pair or full roster. Choose a feed with the scoreboard visible during play.")
            raise SystemExit("Auto start unclear. Choose a clip that includes the countdown from 0:20 with the scoreboard visible.")
        # Refine to 0.2 s around the first 0:19.
        fine = read_overlay(video, d, fps=5.0, start=max(0.0, coarse - 1.0), duration=3.0, tag="fine")
        auto_start = find_auto_start(fine + [r for r in rows if r[0] > coarse + 2]) or coarse
        teams = {side: Counter(tuple(p[side]) for _, p, _ in rows if len(p[side]) == 3).most_common(2) for side in ("blue", "red")}
        titles = Counter(p["title"] for _, p, _ in rows if p["title"]).most_common(1)
        timeline = {"auto_start": round(auto_start, 2), "duration": duration,
                    "title": titles[0][0] if titles else name,
                    "teams": {s: list(v[0][0]) if v else [] for s, v in teams.items()},
                    "teams_votes": {s: [[list(k), n] for k, n in v] for s, v in teams.items()},
                    "seconds": [{"t": t, **{k: p[k] for k in ("clock", "blue_score", "red_score")}} for t, p, _ in rows]}
        timeline_path.write_text(json.dumps(timeline, indent=1))
    log(f"auto starts at {timeline['auto_start']} s; overlay teams blue {timeline['teams']['blue']} red {timeline['teams']['red']}")

    frames = d / "frames"
    length = min(MATCH_S + 2, (duration or 1e9) - timeline["auto_start"])
    if not frames.is_dir() or len(list(frames.glob("f_*.jpg"))) < int(length * FPS) - 5:
        if frames.exists():
            shutil.rmtree(frames)
        frames.mkdir()
        log(f"cutting {length:.0f} s of frames at {FPS} fps")
        subprocess.run([ffmpeg(), "-v", "error", "-y", "-ss", f"{timeline['auto_start']:.3f}", "-i", str(video),
                        "-t", f"{length:.3f}", "-vf", f"fps={FPS},scale=1920:1080", "-q:v", "2", "-start_number", "0",
                        str(frames / "f_%04d.jpg")], check=True)
    n = len(list(frames.glob("f_*.jpg")))
    meta_path = d / "match.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({"name": name, "source": source, "title": timeline["title"], "auto_start": timeline["auto_start"],
                 "frames": rel(frames), "frame_count": n, "fps": FPS, "video": rel(video),
                 "overlay_teams": timeline["teams"]})
    if meta.get("status", "needs_calibration") == "needs_calibration":  # not confirmed by a person yet
        meta.update({"blue": timeline["teams"]["blue"], "red": timeline["teams"]["red"], "status": "needs_calibration"})
    meta_path.write_text(json.dumps(meta, indent=2))
    log(f"prepared matches/{name}: {n} frames. Next: check the teams and calibrate the camera.")
    return meta


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT))


def write_config(name, blue, red, calibration, crop=None, weights=None, start_pixels=None):
    """Match config for consistent_ids.py / gap_bridge.py / identity_paths.py."""
    d = MATCHES / name
    meta = json.loads((d / "match.json").read_text())
    cal = json.loads((ROOT / calibration).read_text())
    weights = weights or next((w for w in DEFAULT_WEIGHTS if (ROOT / w).is_file()), DEFAULT_WEIGHTS[-1])
    crop = crop or cal.get("crop") or [0, 110, 1920, 720]
    cfg = {"name": meta["title"], "frames": meta["frames"], "t0": meta["auto_start"], "fps": meta["fps"],
           "crop": [int(v) for v in crop], "blue": [str(t) for t in blue], "red": [str(t) for t in red],
           "weights": weights, "calibration": calibration, "video": meta["video"]}
    if start_pixels:
        cfg["start_pixels"] = start_pixels
    (d / "match_config.json").write_text(json.dumps(cfg, indent=2))
    meta.update({"blue": cfg["blue"], "red": cfg["red"], "calibration": calibration, "status": "ready"})
    (d / "match.json").write_text(json.dumps(meta, indent=2))
    return d / "match_config.json"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--name", required=True)
    a.add_argument("--source", required=True, help="YouTube URL or a local video file")
    c = sub.add_parser("config")
    c.add_argument("--name", required=True)
    c.add_argument("--blue", required=True, help="three team numbers, comma separated")
    c.add_argument("--red", required=True)
    c.add_argument("--calibration", required=True)
    c.add_argument("--weights")
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,60}", args.name):
        raise SystemExit("Use letters, numbers, - and _ for the name.")
    if args.cmd == "prepare":
        prepare(args.name, args.source)
    else:
        print(write_config(args.name, args.blue.split(","), args.red.split(","), args.calibration, weights=args.weights))


if __name__ == "__main__":
    main()
