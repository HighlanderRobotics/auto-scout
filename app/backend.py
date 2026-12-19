"""Auto Scout desktop app backend: a small local HTTP server (127.0.0.1 only).

Serves the UI (app/ui), run artifacts (runs/, with byte ranges so videos seek) and a JSON API that
starts the local pipeline as subprocesses, one job at a time, and reports progress. Plain standard
library plus the repo's own scripts, so it runs the same way on macOS, Windows and Linux.
No Claude API calls are made by any step the app starts.
"""
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import live_scout  # noqa: E402
from serve_runs import RunHandler  # noqa: E402

UI = ROOT / "app" / "ui"
RUNS = ROOT / "runs"
MATCHES = ROOT / "matches"
LOGS = ROOT / "logs"
NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,60}$")
SHARE_FILES = ("animation.html", "team_boxes.mp4", "paths.mp4", "paths.json", "calibration_check.jpg")


def python():
    """The interpreter running the app (the repo's .venv when launched normally)."""
    return sys.executable


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


# ---------------------------------------------------------------- discovery

def list_matches():
    out = []
    for p in sorted((ROOT / "configs").glob("identity_*.json")):
        try:
            c = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        frames = ROOT / c.get("frames", "")
        out.append({"path": rel(p), "name": c.get("name") or p.stem.replace("identity_", "").replace("_", " "),
                    "blue": c.get("blue", []), "red": c.get("red", []), "t0": c.get("t0", 0),
                    "frames_ready": frames.is_dir() and any(frames.glob("*.jpg"))})
    return out


def list_calibrations():
    out = []
    for p in sorted((ROOT / "configs").glob("*camera*.json")) + sorted(MATCHES.glob("*/calibration.json")):
        try:
            c = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if "image_points" in c and "translations" not in c:
            name = c.get("name", p.stem) if p.parent.parent != MATCHES else f"{p.parent.name} (clicked)"
            out.append({"path": rel(p), "name": name, "landmarks": len(c["image_points"])})
    return out


def list_videos():
    return [{"path": rel(p), "name": p.name, "mb": round(p.stat().st_size / 1e6)} for p in sorted(ROOT.glob("*.mp4"))]


def list_identity_runs():
    out = []
    for p in sorted(RUNS.iterdir()) if RUNS.is_dir() else []:
        if (p / "predictions").is_dir() and (p / "tracklets.json").is_file():
            meta = read_json(p / "app_run.json") or {}
            score = read_json(p / "score.json") or {}
            out.append({"name": p.name, "match": meta.get("match"), "bridged": (p / "predictions_bridged").is_dir(),
                        "correct": score.get("correct"), "wrong": score.get("wrong"),
                        "modified": p.stat().st_mtime})
    return sorted(out, key=lambda r: -r["modified"])


def list_maps():
    out = []
    for p in RUNS.iterdir() if RUNS.is_dir() else []:
        html = p / "animation.html"
        if p.name.endswith("_share"):
            continue
        summary = p / "map_summary.json"
        data = read_json(summary if summary.is_file() else p / "paths.json") if html.is_file() else None
        if not data:
            continue
        teams = [{"id": t["id"], "color": t.get("color")} for t in data.get("tracks", [])]
        out.append({"name": p.name, "title": data.get("title", p.name), "teams": teams,
                    "identity": str(data.get("identity_note", "")).startswith("Names from consistent_ids.py")
                    or (p / "app_run.json").is_file(),
                    "duration": data.get("duration"), "modified": html.stat().st_mtime,
                    "video": (p / "team_boxes.mp4").is_file() or (p / "tracking.mp4").is_file(),
                    "share_zip": (RUNS / f"{p.name}_share.zip").is_file()})
    return sorted(out, key=lambda m: (not m["identity"], -m["modified"]))


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- jobs

def wait_for_step(proc, tournament, log):
    """Tie the macOS idle-sleep assertion to this worker, including on cancellation."""
    guard = None
    if tournament and sys.platform == "darwin":
        try:
            guard = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(proc.pid)],
                                     stdout=log, stderr=subprocess.STDOUT)
        except OSError as exc:
            print(f"Cannot prevent idle sleep: {exc}", file=log, flush=True)
    try:
        return proc.wait()
    finally:
        if guard is not None:
            if guard.poll() is None:
                guard.terminate()
            guard.wait()


def step_error(title, output):
    for line in reversed(output.splitlines()):
        if line.startswith(("Missing scoreboard.", "Auto start unclear.", "Unreadable video.")):
            return line[:240]
    for marker, advice in [
        ("No space left", "Storage full. Free space and retry this match."),
        ("Sign in", "YouTube requested sign-in. Use a saved recording or retry later."),
        ("HTTP Error 403", "YouTube refused the transfer. Retry later or choose a local video."),
        ("IDENTITY_UNVERIFIED", "Lovat could not confirm the match title and all six team numbers. Check the roster and scoreboard crop."),
        ("timed out", "The connection timed out. Check the network and retry."),
    ]:
        if marker in output:
            return advice
    return f"{title} failed. Open the technical log for details."


class Job:
    def __init__(self, name, steps, meta):
        self.id = uuid.uuid4().hex[:10]
        self.name, self.meta = name, meta
        self.steps = [{"title": t, "cmd": c, "status": "pending", "started": None, "ended": None} for t, c in steps]
        self.status, self.error, self.created = "queued", None, time.time()
        kind = meta.get("kind")
        self.log_path = LOGS / (f"app_{name}_{kind}.log" if kind else f"app_{name}.log")
        self.proc = None
        self.cancelled = False
        self.lock = threading.Lock()

    def view(self, tail=120):
        lines = []
        if tail and self.log_path.is_file():
            with self.log_path.open("r", errors="replace") as f:
                lines = f.readlines()[-tail:]
        return {"id": self.id, "name": self.name, "meta": self.meta, "status": self.status, "error": self.error,
                "created": self.created, "log": "".join(lines), "log_path": rel(self.log_path),
                "steps": [{k: s[k] for k in ("title", "status", "started", "ended")} for s in self.steps]}

    def iter_steps(self):
        return iter(self.steps)

    def run(self):
        LOGS.mkdir(exist_ok=True)
        self.status = "running"
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=str(ROOT))
        with self.log_path.open("a") as log:
            for step in self.iter_steps():
                if self.meta.get("event"):
                    with QUEUE.cv:
                        QUEUE.cv.wait_for(lambda: self.cancelled or self.meta["event"] not in QUEUE.paused)
                if self.cancelled:
                    step["status"] = "skipped"
                    continue
                step["status"], step["started"] = "running", time.time()
                log.write(f"\n=== {step['title']} ===\n$ {' '.join(step['cmd'])}\n")
                log.flush()
                with self.lock:
                    self.proc = subprocess.Popen(step["cmd"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                code = wait_for_step(self.proc, self.meta.get("event"), log)
                step["ended"] = time.time()
                if self.cancelled:
                    step["status"] = "cancelled"
                    continue
                if code != 0:
                    with self.log_path.open("rb") as source:
                        source.seek(max(0, self.log_path.stat().st_size - 16384))
                        tail = source.read().decode(errors="replace").rsplit("===", 1)[-1]
                    self.error = step_error(step["title"], tail)
                    if "lovat_ocr.py" in step["cmd"] and "IDENTITY_UNVERIFIED" in tail.strip().split("\n")[-1]:
                        d = match_dir(self.name)
                        if not (d / "lovat.json").exists():
                            step["status"] = "warning"
                            self.meta["warning"] = self.error + " Tracking continued without fuel OCR. Working files retained."
                            (d / "ocr_warning.json").write_text(json.dumps(self.meta["warning"]))
                            self.error = None
                            continue
                    step["status"], self.status = "failed", "failed"
                    for rest in self.steps:
                        if rest["status"] == "pending":
                            rest["status"] = "skipped"
                    return
                step["status"] = "done"
                log.write(f"--- {step['title']} finished in {step['ended'] - step['started']:.0f} s\n")
                log.flush()
        self.status = "cancelled" if self.cancelled else "done"

    def cancel(self):
        self.cancelled = True
        if self.status == "queued":
            self.status = "cancelled"
        with self.lock:
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()


class JobQueue:
    """Runs one job at a time (the steps share the GPU)."""

    def __init__(self):
        self.jobs, self.order = {}, []
        self.cv = threading.Condition()
        self.paused = set()
        self.closing = False
        threading.Thread(target=self.worker, daemon=True).start()

    def add(self, job):
        with self.cv:
            self.jobs[job.id] = job
            self.order.append(job.id)
            self.cv.notify()
        return job

    def worker(self):
        while True:
            with self.cv:
                def available():
                    return next((j for j in self.jobs.values() if not self.closing and j.status == "queued"
                                 and j.meta.get("event") not in self.paused), None)
                job = self.cv.wait_for(available)
                job.status = "running"
            try:
                if not job.cancelled:
                    job.run()
                    finish_meta(job)
            except Exception as e:  # keep the queue alive; report on the job
                job.status, job.error = "failed", str(e) or "Could not finish this match. Check the technical log."

            finally:
                if isinstance(job, TournamentJob):
                    with self.cv:
                        try:
                            save_pending()
                        except OSError as exc:
                            self.paused.add(job.meta["event"])
                            job.error = f"Could not save queue: {exc}"

    def shutdown(self):
        LIVE.stop.set()
        if LIVE.thread and LIVE.thread.is_alive():
            LIVE.thread.join(timeout=6)
        with self.cv:
            self.closing = True
            # The last checkpoint still includes the running job. Restore it
            # paused under a fresh attempt on the next launch.
            for job in self.jobs.values():
                if job.status == "running":
                    job.cancel()
            self.cv.notify_all()

    def busy(self):
        return any(j.status in ("queued", "running") for j in list(self.jobs.values()))


LIVE = live_scout.Monitor()
QUEUE = JobQueue()


def naming_flags(body):
    """Accept old clients' quick flag as well as the explicit naming selector."""
    mode = body.get("naming", "quick" if body.get("quick") else "standard")
    if mode == "standard":
        return []
    if mode == "quick":
        return ["--metric-steps", "800"]
    if mode in ("frozen", "selective", "coverage"):
        return ["--appearance", "frozen"]
    raise ValueError("Choose standard, quick, frozen, selective or coverage robot naming.")


def plan_job(body):
    """Validate a New map request and turn it into pipeline steps."""
    name = str(body.get("name", "")).strip()
    if not NAME_OK.match(name):
        raise ValueError("Use letters, numbers, - or _ for the name (up to 60 characters).")
    match = ROOT / str(body.get("match", ""))
    calibration = ROOT / str(body.get("calibration", ""))
    video = ROOT / str(body.get("video", ""))
    for label, p in (("Match", match), ("Camera calibration", calibration), ("Video", video)):
        if not p.is_file() or ROOT not in p.resolve().parents:
            raise ValueError(f"{label} file not found.")
    start, duration = float(body.get("start", 5.5)), float(body.get("duration", 20))
    if not 0 <= start < 1e5 or not 0 < duration <= 600:
        raise ValueError("Start and length must be positive seconds (length up to 600).")
    map_dir = RUNS / f"{name}_map"
    if map_dir.exists():
        raise ValueError(f"runs/{map_dir.name} already exists. Pick another name.")
    reuse = str(body.get("reuse") or "")
    py, m = python(), rel(match)
    steps = []
    if reuse:
        ids_dir = RUNS / reuse
        if not (ids_dir / "predictions").is_dir():
            raise ValueError("The robot-naming run to reuse has no predictions.")
    else:
        ids_dir = RUNS / f"{name}_ids"
        if ids_dir.exists():
            raise ValueError(f"runs/{ids_dir.name} already exists. Pick another name.")
        steps += [("Track robots and read bumpers", [py, "-u", "consistent_ids.py", "local", "--match", m, "--out", rel_new(ids_dir)] + naming_flags(body)),
                  ("Name every robot", [py, "-u", "consistent_ids.py", "solve", "--match", m, "--out", rel_new(ids_dir)] + naming_flags(body))]
    if body.get("bridge", True) and (reuse == "" or not (ids_dir / "predictions_bridged").is_dir() or body.get("rebridge")):
        steps.append(("Fill trench passes and short gaps", [py, "-u", "gap_bridge.py", "--match", m, "--run", rel_new(ids_dir)]))
    steps.append(("Draw the 2D map", [py, "-u", "identity_paths.py", "--match", m, "--run", rel_new(ids_dir),
                                      "--calibration", rel(calibration), "--video", rel(video), "--start", f"{start:g}",
                                      "--duration", f"{duration:g}", "--out", rel_new(map_dir)]
                  + ([] if body.get("bridge", True) else ["--predictions-name", "predictions"])))
    meta = {"match": m, "calibration": rel(calibration), "video": rel(video), "start": start, "duration": duration,
            "ids_run": ids_dir.name, "map": map_dir.name, "reused": bool(reuse)}
    return Job(name, steps, meta)


def rel_new(path):
    return os.path.relpath(path, ROOT)


def finish_meta(job):
    """After a job, record what made each folder so the app can show it later."""
    if job.status != "done":
        return
    for folder in (job.meta.get("ids_run"), job.meta.get("map")):
        if not folder:
            continue
        p = RUNS / folder
        if p.is_dir() and not (p / "app_run.json").exists():
            (p / "app_run.json").write_text(json.dumps({**job.meta, "made_by": "Auto Scout app", "at": time.time()}, indent=2))


def make_share_zip(map_name):
    src = RUNS / map_name
    if not NAME_OK.match(map_name) or not (src / "animation.html").is_file():
        raise ValueError("Map not found.")
    target = RUNS / f"{map_name}_share.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for f in SHARE_FILES:
            if (src / f).is_file():
                z.write(src / f, f"{map_name}/{f}")
    return target


def reveal(path):
    path = Path(path).resolve()
    if ROOT not in path.parents and path != ROOT:
        raise ValueError("Outside the project folder.")
    system = platform.system()
    if system == "Darwin":
        subprocess.Popen(["open", "-R", str(path)])
    elif system == "Windows":
        subprocess.Popen(["explorer", "/select,", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path if path.is_dir() else path.parent)])


# ---------------------------------------------------------------- scout a match

def match_dir(name):
    if not NAME_OK.match(str(name)):
        raise ValueError("Use letters, numbers, - or _ for the match name (up to 60 characters).")
    return MATCHES / name


def list_scouts():
    out = []
    for d in sorted(MATCHES.iterdir()) if MATCHES.is_dir() else []:
        meta = read_json(d / "match.json")
        if not meta:
            continue
        report = RUNS / f"{d.name}_scout" / "report.html"
        mp = RUNS / f"{d.name}_map" / "animation.html"
        fuel = RUNS / f"{d.name}_balls" / "index.html"
        legacy = RUNS / f"{d.name}_fuel" / "index.html"
        out.append({"name": d.name, "title": meta.get("title"), "status": "done" if report.is_file() else meta.get("status"),
                    "blue": meta.get("blue"), "red": meta.get("red"), "auto_start": meta.get("auto_start"),
                    "fuel": fuel.parent.name if fuel.is_file() else None,
                    "legacy_fuel": legacy.parent.name if legacy.is_file() else None,
                    "can_track_fuel": (d/"video.mp4").is_file() and (d/"calibration.json").is_file()
                                      and isinstance(meta.get("auto_start"), (int,float)),
                    "report": f"{d.name}_scout" if report.is_file() else None, "map": f"{d.name}_map" if mp.is_file() else None,
                    "calibrated": (d / "calibration.json").is_file(), "modified": (d / "match.json").stat().st_mtime})
    return sorted(out, key=lambda m: -m["modified"])


def plan_fuel(name):
    folder = match_dir(name)
    meta = read_json(folder/"match.json") or {}
    if not ((folder/"video.mp4").is_file() and (folder/"calibration.json").is_file()
            and isinstance(meta.get("auto_start"), (int,float))):
        raise ValueError("Fuel tracking needs the original match video, auto start and field calibration.")
    out = RUNS / f"{name}_balls"
    if (out/"index.html").exists():
        raise ValueError("This match already has a fuel replay.")
    step = ("Track fuel across the field", [python(), "-u", "fuel_tracks.py", rel(folder), "--out", rel_new(out)])
    return Job(name, [step], dict(kind="fuel", scout=name, fuel=out.name))


def scout_detail(name):
    d = match_dir(name)
    meta = read_json(d / "match.json")
    if not meta:
        raise ValueError("Match not prepared yet.")
    from field_calibration import LANDMARKS
    frames = sorted((d / "frames").glob("f_*.jpg"))
    picks = [frames[i].name for i in (0, 50, 150, 400) if i < len(frames)]
    timeline = read_json(d / "timeline.json") or {}
    return {"meta": meta, "frames": picks, "votes": timeline.get("teams_votes"),
            "calibration": read_json(d / "calibration.json"),
            "check": "calibration_check.jpg" if (d / "calibration_check.jpg").is_file() else None,
            "landmarks": [{"key": k, "label": lbl, "hint": hint} for k, lbl, _, hint in LANDMARKS]}


def calibrate(name, body):
    """Fit clicked landmarks (or reuse another calibration's clicks) and draw the check image."""
    import cv2
    import field_calibration as FC
    d = match_dir(name)
    frame = str(body.get("frame") or "f_0000.jpg")
    if not re.fullmatch(r"f_\d{4}\.jpg", frame) or not (d / "frames" / frame).is_file():
        raise ValueError("Frame not found.")
    if body.get("reuse"):
        src = ROOT / str(body["reuse"])
        cal = read_json(src) if src.is_file() and ROOT in src.resolve().parents else None
        if not cal or "image_points" not in cal:
            raise ValueError("That calibration could not be read.")
        keys = cal.get("landmarks")
        if keys and all(k in FC.LANDMARK_BY_KEY for k in keys):
            points = dict(zip(keys, cal["image_points"]))
        else:  # older calibrations: refit from their own point pairs
            points = None
            import numpy as np
            H, _ = cv2.findHomography(np.array(cal["image_points"], float), np.array(cal["field_points"], float), 0)
            res = {"reused": 0.0}
    else:
        points = {k: [float(v[0]), float(v[1])] for k, v in (body.get("points") or {}).items() if k in FC.LANDMARK_BY_KEY}
    if points is not None:
        H, res = FC.fit(points)
    crop = FC.default_crop(H)
    if body.get("crop_bottom"):
        crop[3] = int(min(1080, max(crop[1] + 200, int(body["crop_bottom"]))))
    image = cv2.imread(str(d / "frames" / frame))
    cv2.imwrite(str(d / "calibration_check.jpg"), FC.draw_check(image, H, points, crop))
    if points is not None:
        cal = FC.calibration_json(H, points, res, f"{name} camera", crop)
    else:
        cal = {**cal, "crop": crop, "name": f"{name} camera (from {Path(body['reuse']).name})"}
    cal["frame"] = frame
    (d / "calibration.json").write_text(json.dumps(cal, indent=2))
    worst = max(res.values()) if res else 0
    return {"residual_inches": res, "worst_inches": worst, "crop": crop, "check": "calibration_check.jpg",
            "advice": "Looks good." if worst <= 12 else "One click looks off by more than a foot; check the highlighted points."}


def plan_prepare(body):
    name = str(body.get("name", "")).strip()
    d = match_dir(name)
    source = str(body.get("source", "")).strip()
    if not source:
        raise ValueError("Paste a YouTube link or choose a video file.")
    if not re.match(r"https?://", source):
        p = Path(source).expanduser()
        if not p.is_file():
            raise ValueError(f"Video file not found: {source}")
        source = str(p.resolve())
    elif not re.match(r"https?://([a-z0-9-]+\.)*(youtube\.com|youtu\.be)/", source):
        raise ValueError("Only YouTube links can be downloaded; for other sites save the video and choose the file.")
    if (d / "match.json").exists() and not body.get("again"):
        raise ValueError(f"matches/{name} already exists. Pick another name.")
    steps = [("Get the video and read the scoreboard", [python(), "-u", "scout_match.py", "prepare", "--name", name, "--source", source])]
    return Job(name, steps, {"kind": "prepare", "scout": name, "source": source})


def require_ocr():
    import lovat_ocr
    if not (lovat_ocr.BINARY.is_file() and lovat_ocr.TEMPLATE.is_file()):
        raise ValueError("Install the Lovat OCR service and template in bin/lovat first.")


def plan_scout(name, body):
    import scout_match
    d = match_dir(name)
    blue = [str(t).strip() for t in body.get("blue", [])]
    red = [str(t).strip() for t in body.get("red", [])]
    if len(blue) != 3 or len(red) != 3 or not all(re.fullmatch(r"\d{1,5}", t) for t in blue + red) or len(set(blue + red)) != 6:
        raise ValueError("Enter six different team numbers, three per alliance.")
    if not (d / "calibration.json").is_file():
        raise ValueError("Calibrate the camera first.")
    ids, mp, rep = RUNS / f"{name}_ids", RUNS / f"{name}_map", RUNS / f"{name}_scout"
    for p in (ids, mp, rep):
        if p.exists():
            raise ValueError(f"runs/{p.name} already exists (this match was already scouted).")
    from field_guard import checked_starts
    starts = checked_starts(body.get("start_pixels", {}), blue + red)
    cfg_path = scout_match.write_config(name, blue, red, rel(d / "calibration.json"), start_pixels=starts)
    meta = read_json(d / "match.json")
    py, m, cal = python(), rel(cfg_path), rel(d / "calibration.json")
    steps = [("Track robots and read bumpers", [py, "-u", "consistent_ids.py", "local", "--match", m, "--out", rel_new(ids)] + naming_flags(body)),
             ("Name every robot", [py, "-u", "consistent_ids.py", "solve", "--match", m, "--out", rel_new(ids)] + naming_flags(body)),
             ("Fill trench passes and short gaps", [py, "-u", "gap_bridge.py", "--match", m, "--run", rel_new(ids)]),
             ("Draw the path map (auto and full match)", [py, "-u", "identity_paths.py", "--match", m, "--run", rel_new(ids), "--calibration", cal,
                                         "--video", meta["video"], "--start", f"{meta['auto_start']:g}", "--duration", f"{scout_match.MATCH_S:g}",
                                         "--out", rel_new(mp)]),
             ("Write the scouting report", [py, "-u", "scout_report.py", "--match", m, "--run", rel_new(ids), "--calibration", cal,
                                            "--timeline", rel(d / "timeline.json"), "--map-link", f"../{mp.name}/animation.html",
                                            "--out", rel_new(rep)])]
    require_ocr()
    source = meta.get("source", "")
    video = re.search(r"(?:youtu\.be/|[?&]v=)([a-zA-Z0-9_-]{11})", source)
    video_id = body.get("video") or (video[1] if video else "")
    match_key = body.get("key", name)
    if not body.get("event"):
        # Single-match videos can have arbitrary local names. Require an exact
        # video and roster match before attaching an offline official record.
        for cache in sorted((RUNS / "events").glob("2026*.json")) if video_id else []:
            try:
                rows = event_rows({"event": cache.stem, "matches": json.loads(cache.read_text())})
            except (OSError, ValueError):
                continue
            found = next((r for r in rows if r["video"] == video_id and set(r["blue"]) == set(blue)
                          and set(r["red"]) == set(red)), None)
            if found:
                match_key = found["key"]
                (d / "official.json").write_text(json.dumps(found["official"]))
                break
    if body.get("naming") in ("selective","coverage"):
        cmd = next(cmd for _,cmd in steps if "identity_paths.py" in cmd)
        cmd.extend(["--selective",match_key])
        weights = RUNS / "crabbots" / "appearance-v2" / "best.pt"
        if weights.is_file():
            cmd.extend(["--appearance-weights",rel(weights)])
        if body.get("naming")=="coverage":
            cmd.append("--recover-coverage")
            detector = RUNS / "crabbots" / "detector-vH2" / "best.pt"
            if detector.is_file():
                cmd.extend(["--vh2-weights",rel(detector)])
    steps.insert(0, ("Read fuel and total points with Lovat OCR",
                     [py, "-u", "lovat_ocr.py", rel(d), match_key, video_id, *blue, *red]))
    return Job(name, steps, {"kind": "scout", "scout": name, "match": m, "video": meta["video"], "start": meta["auto_start"],
                             "duration": scout_match.MATCH_S, "ids_run": ids.name, "map": mp.name, "report": rep.name})


def event_rows(body):
    """Load a TBA event export, an offline snapshot, or the live schedule."""
    event = str(body.get("event", "")).strip().lower()
    if not re.fullmatch(r"2026[a-z0-9]{2,30}", event):
        raise ValueError("Enter a 2026 TBA event key such as 2026cagle.")
    rows = body.get("matches")
    if rows is None:
        import urllib.request
        cache = RUNS / "events" / f"{event}.json"
        key = os.environ.get("TBA_AUTH_KEY")
        try:
            if cache.is_file():
                rows = json.loads(cache.read_text())
            elif key:
                request = urllib.request.Request(
                    f"https://www.thebluealliance.com/api/v3/event/{event}/matches",
                    headers={"X-TBA-Auth-Key": key})
                with urllib.request.urlopen(request, timeout=20) as response:
                    rows = json.load(response)
            else:
                raise ValueError("Choose a TBA matches JSON file or set TBA_AUTH_KEY before launching.")
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Could not load the schedule. Check the event, file or TBA connection.") from exc
    if not isinstance(rows, list) or not rows or len(rows) > 500:
        raise ValueError("Expected a nonempty TBA event matches array (up to 500).")
    seen = set()
    result = []
    for row in rows:
        if not isinstance(row, dict) or row.get("event_key") != event:
            raise ValueError("Every match must belong to the selected event.")
        name = str(row.get("key"))
        if not re.fullmatch(event + r"_(qm\d+|(?:ef|qf|sf|f)\d+m\d+)", name) or name in seen:
            raise ValueError("Invalid or duplicate TBA match key.")
        seen.add(name)
        try:
            teams = {s: [t.removeprefix("frc") for t in row["alliances"][s]["team_keys"]]
                     for s in ("blue", "red")}
            video = next((v["key"] for v in row.get("videos", []) if v.get("type") == "youtube"
                          and re.fullmatch(r"[\w-]{11}", v.get("key", ""), re.ASCII)), None)
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError(f"Malformed TBA data for {name}.") from exc
        status = "ready"
        roster = teams["blue"] + teams["red"]
        if any(len(x) != 3 for x in teams.values()) or len(set(roster)) != 6 or not all(
                re.fullmatch("[0-9]{1,5}", t) for t in roster):
            status = "incomplete roster"
        elif not video:
            status = "no video"
        official = {}
        for side in ("blue", "red"):
            total = row["alliances"][side].get("score")
            breakdown = row.get("score_breakdown") or {}
            try:
                fuel = breakdown[side]["hubScore"]["totalCount"]
            except (KeyError, TypeError):
                fuel = None
            official[side] = {k: v for k, v in (("total", total), ("fuel", fuel))
                              if type(v) is int and v >= 0}
            fields = (breakdown.get(side) or {}) if isinstance(breakdown, dict) else {}
            if isinstance(fields, dict):
                for label, field in (("foul", "foulPoints"), ("auto_tower", "autoTowerPoints"),
                                     ("end_tower", "endGameTowerPoints"), ("adjustment", "adjustPoints")):
                    value = fields.get(field)
                    if type(value) is int and (value >= 0 or label == "adjustment"):
                        official[side][label] = value
        result.append(dict(key=name, event=event, video=video, status=status, official=official, **teams))

    def order(row):
        code = row["key"].split("_")[1]
        return (["qm", "ef", "qf", "sf", "f"].index(re.match("[a-z]+", code)[0]),
                *map(int, re.findall(r"\d+", code)))
    return sorted(result, key=order)


def event_plan(rows):
    active = {j.meta.get("match_key", j.name) for j in list(QUEUE.jobs.values())
              if j.status in ("running", "queued")}
    completed = {}
    for report in RUNS.glob("*_scout/report.html"):
        alias = report.parent.name[:-6]
        if NAME_OK.fullmatch(alias):
            info = read_json(MATCHES / alias / "match.json") or {}
            completed[info.get("source")] = alias
    for row in rows:
        key = row["key"]
        source = "https://www.youtube.com/watch?v=" + (row["video"] or "")
        if source in completed and row["video"]:
            row.update(status="complete", name=completed[source])
            continue
        name = key
        attempt = 0
        while True:
            if key in active or name in active:
                row["status"] = "queued"
                break
            if (RUNS / f"{name}_scout" / "report.html").is_file():
                row["status"] = "complete"
                break
            if not match_dir(name).exists() and not any(
                    (RUNS / f"{name}_{s}").exists() for s in ("ids", "map", "scout")):
                break
            # Never overwrite a partial run or reuse an unverified video.
            attempt += 1
            name = f"{key}_retry{attempt}"
        row["name"] = name
    return rows


def save_pending():
    """Persist inputs, never subprocess commands. Caller holds QUEUE.cv."""
    if getattr(QUEUE, "closing", False):
        return
    jobs = [j.settings() for j in QUEUE.jobs.values()
            if isinstance(j, TournamentJob) and j.status in ("running", "queued", "failed")]
    path = RUNS / "tournament-queue.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs))
    tmp.replace(path)


def rebuild(settings):
    row = settings["row"]
    body = dict(event=row["event"], matches=[dict(key=row["key"], event_key=row["event"],
                alliances={s: dict(team_keys=row[s]) for s in ("blue", "red")},
                videos=[dict(type="youtube", key=row["video"] or "")])])
    parsed = event_rows(body)[0]
    if row.get("clip"):
        validate_clip(row["clip"])
        if parsed["status"] == "no video":
            parsed["status"] = "ready"
        parsed.update(clip=row["clip"], video="")
    current = event_plan([parsed])[0]
    current["official"] = row.get("official", {})
    if current["status"] != "ready":
        return None
    if settings["calibration"] not in [c["path"] for c in list_calibrations()]:
        raise ValueError("Saved calibration missing. Preview the event again.")
    naming_flags(settings)
    return TournamentJob(current, settings["calibration"], settings["naming"],
                         settings["compact"])


def restore_pending():
    with QUEUE.cv:
        for item in read_json(RUNS / "tournament-queue.json") or []:
            try:
                job = rebuild(item)
                if job:
                    QUEUE.paused.add(job.meta["event"])
                    QUEUE.add(job)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                print("Could not restore tournament entry:", exc)


def control_event(action, event):
    with QUEUE.cv:
        jobs = [j for j in QUEUE.jobs.values() if event and j.meta.get("event") == event]
        if not jobs:
            raise ValueError("No matching tournament jobs.")
        if action == "pause":
            QUEUE.paused.add(event)
        elif action == "resume":
            QUEUE.paused.discard(event)
        elif action == "cancel":
            for job in jobs:
                if job.status == "queued":
                    job.cancel()
            if not any(j.status == "running" for j in jobs):
                QUEUE.paused.discard(event)
        elif action == "restart":
            for job in jobs:
                if job.status == "failed":
                    replacement = rebuild(job.settings())
                    if replacement:
                        QUEUE.add(replacement)
                    job.status = "cancelled"
        save_pending()
        QUEUE.cv.notify_all()


def clean_tournament(job):
    """Drop only generated caches from a fresh job, after checking retained artifacts."""
    name = job.name
    d = match_dir(name)
    ids, mp, rep = [RUNS / f"{name}_{s}" for s in ("ids", "map", "scout")]
    if any(p.is_symlink() for p in (MATCHES, RUNS, d, ids, mp, rep)):
        raise ValueError("Refusing cleanup through a symbolic link.")
    meta = read_json(d / "match.json") or {}
    robots = (read_json(rep / "report.json") or {}).get("robots", [])
    teams = job.row["blue"] + job.row["red"]
    paths = read_json(mp / "paths.json") or {}
    if (meta.get("source") != job.meta["source"] or sorted(r["team"] for r in robots) != sorted(teams)
            or not any(r.get("path") for r in robots)
            or not paths.get("tracks")
            or not (mp / "animation.html").is_file() or not (rep / "report.html").is_file()
            or not (read_json(rep / "lovat.json") or {}).get("channels")
            or not (rep / "scoreboard.csv").is_file()):
        raise ValueError("Output verification failed. Preserved working files.")
    for folder, pattern in ((d / "frames", r"f_\d+\.jpg"), (ids / "ocr_crops", r"d\d+_\d+\.jpg")):
        if folder.is_dir() and not folder.is_symlink():
            for p in folder.iterdir():
                if re.fullmatch(pattern, p.name) and p.is_file() and not p.is_symlink():
                    p.unlink()
    for path in (d / "video.mp4", ids / "metric_net.pt", ids / "metric_embeddings.npz"):
        if path.is_file() and not path.is_symlink():
            path.unlink()
    summary = {key: paths.get(key) for key in ("title", "duration")}
    summary["tracks"] = [dict(id=t["id"], color=t.get("color")) for t in paths["tracks"]]
    (mp / "map_summary.json").write_text(json.dumps(summary))
    (d / "compact.json").write_text(json.dumps({"source": meta["source"], "cleaned": time.time()}))


class TournamentJob(Job):
    def __init__(self, row, calibration, naming, compact=False):
        self.compact = compact
        self.row, self.calibration, self.naming = row, calibration, naming
        name = row["name"]
        source = (str(validate_clip(row["clip"])) if row.get("clip")
                  else "https://www.youtube.com/watch?v=" + row["video"])
        prep = plan_prepare(dict(name=name, source=source))
        super().__init__(name, [], dict(prep.meta, kind="event", event=row["event"], match_key=row["key"]))
        self.steps = prep.steps

    def settings(self):
        return dict(row=self.row, calibration=self.calibration, naming=self.naming,
                    compact=self.compact)

    def iter_steps(self):
        require_ocr()
        if match_dir(self.name).exists():
            raise ValueError("Match folder already exists. Restart with a new attempt.")
        if shutil.disk_usage(ROOT).free < 2 * 1024**3:
            with QUEUE.cv:
                QUEUE.paused.add(self.row["event"])
            raise ValueError("Less than 2 GiB free. Free space and preview the event again.")
        # Reserve a fresh directory. Even a concurrent external creator cannot
        # turn an existing folder into a cleanup target.
        match_dir(self.name).mkdir(parents=True, exist_ok=False)
        yield self.steps[0]
        if self.cancelled:
            return
        d = match_dir(self.name)
        meta = read_json(d / "match.json")
        for side in ("blue", "red"):
            observed = set(meta["overlay_teams"][side])
            if len(observed) == 3 and len(observed.intersection(self.row[side])) < 2:
                raise ValueError(f"{side.title()} overlay disagrees with TBA. Check the video manually.")
        if (d / "calibration.json").exists():
            raise ValueError("Camera already configured. Continue this match manually.")
        (d / "official.json").write_text(json.dumps(self.row["official"]))
        if self.row.get("clip"):
            title = re.fullmatch(r"Qualification\s+(\d+)\s+of\s+\d+", meta["title"], re.I)
            if not title or self.row["key"] != f"{self.row['event']}_qm{int(title[1])}":
                raise ValueError("Clip title changed. Check the recording against the schedule.")
        from camera_shift import align
        calibration = align(ROOT / self.calibration, d)
        (d / "calibration.json").write_text(json.dumps(calibration, indent=2))
        scout = plan_scout(self.name, dict(self.row, naming=self.naming))
        self.meta.update(scout.meta)
        if self.compact:
            next(s for s in scout.steps if "identity_paths.py" in s["cmd"])["cmd"].append("--compact")
        self.steps.extend(scout.steps)
        yield from scout.steps
        if self.compact and not self.cancelled and all(s["status"] == "done" for s in self.steps):
            clean_tournament(self)
            if self.row.get("clip"):
                validate_clip(self.row["clip"]).unlink()


def validate_clip(name):
    folder = RUNS / "live"
    if not re.fullmatch(r"[0-9a-f]{32}\.mp4", name):
        raise ValueError("Invalid live recording name.")
    path = folder / name
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Live recording is missing. Try the archived video.")
    return path


def start_live(body):
    rows = event_rows(body)
    if body.get("digest") != hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest():
        raise ValueError("Schedule changed. Preview the event again.")
    camera = body.get("calibration")
    if camera not in [c["path"] for c in list_calibrations()]:
        raise ValueError("Choose a saved calibration for this broadcast camera.")
    require_ocr()
    naming_flags(body)
    schedule = {int(r["key"].split("_qm")[1]): r for r in rows
                if "_qm" in r["key"] and r["status"] in ("ready", "no video")}

    def enqueue(row, path):
        with QUEUE.cv:
            if QUEUE.closing or LIVE.stop.is_set():
                return False
            candidate = event_plan([dict(row, status="ready")])[0]
            if candidate["status"] != "ready":
                return False
            candidate.update(clip=path.name, video="")
            job = TournamentJob(candidate, camera, body.get("naming", "frozen"), body.get("compact") is True)
            QUEUE.add(job)
            save_pending()
            return True

    LIVE.start(body.get("url", ""), RUNS / "live", schedule, enqueue)
    return LIVE.view()


def tournament(body, start=False):
    rows = event_rows(body)
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    with QUEUE.cv:
        event_plan(rows)
        free = round(shutil.disk_usage(ROOT).free / 1024**3, 1)
        if not start:
            return {"rows": rows, "free": free, "digest": digest}
        if body.get("digest") != digest:
            raise ValueError("The schedule changed. Preview it again.")
        calibration = body.get("calibration")
        if calibration not in [c["path"] for c in list_calibrations()]:
            raise ValueError("Choose a saved calibration from this camera.")
        naming_flags(body)
        selected = body.get("selected")
        if not isinstance(selected, list) or not all(isinstance(k, str) for k in selected):
            raise ValueError("Choose matches from the preview.")
        eligible = [r for r in rows if r["status"] == "ready" and r["key"] in selected]
        if not eligible or len(eligible) != len(selected):
            raise ValueError("Match availability changed. Preview the event again.")
        if free < 2:
            raise ValueError("Free at least 2 GiB before starting.")
        require_ocr()
        jobs = [TournamentJob(r, calibration, body.get("naming", "standard"),
                              body.get("compact") is True) for r in eligible]
        for job in jobs:
            QUEUE.add(job)
        try:
            save_pending()
        except OSError as exc:
            for job in jobs:
                job.cancel()
            raise ValueError("Could not save tournament queue") from exc
        return {"first": jobs[0].id, "count": len(jobs)}


def list_reports():
    out = []
    for p in RUNS.glob("*_scout/report.json") if RUNS.is_dir() else []:
        r = read_json(p) or {}
        out.append({"name": p.parent.name, "title": r.get("title"), "score": r.get("score"),
                    "teams": [{"team": x["team"], "alliance": x["alliance"]} for x in r.get("robots", [])],
                    "modified": p.stat().st_mtime})
    return sorted(out, key=lambda r: -r["modified"])


# ---------------------------------------------------------------- HTTP

class AppHandler(RunHandler):
    """/api/* JSON, /runs/* artifacts, everything else from app/ui."""

    def log_message(self, *args):
        pass

    def translate_path(self, path):
        p = unquote(urlparse(path).path)
        if p.startswith("/runs/"):
            base, rest = RUNS, p[len("/runs/"):]
        elif p.startswith("/matches/"):
            base, rest = MATCHES, p[len("/matches/"):]
        else:
            base, rest = UI, p.lstrip("/") or "index.html"
        target = (base / rest).resolve()
        return str(target) if target == base or base in target.parents else str(base / "__missing__")

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, data, code=200):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):
        path = urlparse(self.path).path
        replay = re.fullmatch(r"/runs/([A-Za-z0-9_-]+)/terrain\.(html|json)", path)
        if replay:
            from terrain import upgrade
            folder = RUNS / replay[1]
            source = folder / "paths.json"
            if not source.resolve().is_relative_to(RUNS.resolve()):
                return self.send_error(404)
            data = read_json(source) if source.is_file() else None
            if not data or data.get("identity_mode") != "team":
                if replay[2] == "html" and (folder / "animation.html").is_file():
                    self.send_response(302)
                    self.send_header("Location", "animation.html")
                    self.end_headers()
                    return
                return self.send_error(404, "No team paths for this match")
            payload = json.dumps(upgrade(data), separators=(",", ":")).replace("<", "\\u003c")
            mime = "application/json"
            if replay[2] == "html":
                template = (ROOT / "auto_paths_viewer.html").read_text()
                payload = template.replace("__PATH_DATA__", payload)
                mime = "text/html"
            body = payload.encode()
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path in ("/heatmaps", "/api/heatmaps"):
            import heatmaps
            from urllib.parse import parse_qs
            if path == "/heatmaps":
                payload = heatmaps.page()
                mime = "text/html"
            else:
                prior = parse_qs(urlparse(self.path).query).get("rev", [None])[0]
                payload = heatmaps.snapshot(RUNS, previous=prior)
                mime = "application/json"
            if payload is None:
                self.send_response(204)
                self.end_headers()
                return
            body = payload.encode()
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/auto-paths":
            import auto_routes
            body = auto_routes.page(auto_routes.library(RUNS)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/state":
            return self.send_json({"live": LIVE.view(), "matches": list_matches(), "calibrations": list_calibrations(),
                                   "videos": list_videos(), "identity_runs": list_identity_runs(),
                                   "maps": list_maps(), "scouts": list_scouts(), "reports": list_reports(),
                                   "platform": platform.system(), "busy": QUEUE.busy(), "paused": list(QUEUE.paused),
                                   "jobs": [QUEUE.jobs[i].view(tail=0) for i in reversed(QUEUE.order)]})
        if path.startswith("/api/scout/"):
            try:
                return self.send_json(scout_detail(path.split("/")[3]))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
        if path.startswith("/api/jobs/"):
            job = QUEUE.jobs.get(path.rsplit("/", 1)[-1])
            if job is None:
                return self.send_json({"error": "No such job"}, 404)
            if job.status == "done":
                finish_meta(job)
            return self.send_json(job.view())
        return super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        # Only the app's own page may call the API (blocks other websites posting to localhost).
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            return self.send_json({"error": "Forbidden"}, 403)
        try:
            data = self.body()
            if path == "/api/live/start":
                return self.send_json(start_live(data))
            if path == "/api/live/stop":
                LIVE.stop.set()
                return self.send_json(LIVE.view())
            if path in ("/api/event/preview", "/api/event/start"):
                return self.send_json(tournament(data, path.endswith("/start")))
            if path in ("/api/event/pause", "/api/event/resume", "/api/event/restart", "/api/event/cancel"):
                control_event(path.split("/")[-1], data.get("event"))
                return self.send_json({"ok": True})
            if path == "/api/jobs":
                return self.send_json(QUEUE.add(plan_job(data)).view())
            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                job = QUEUE.jobs.get(path.split("/")[3])
                if job:
                    with QUEUE.cv:
                        job.cancel()
                        if isinstance(job, TournamentJob):
                            save_pending()
                        QUEUE.cv.notify_all()
                return self.send_json({"ok": True})
            if path == "/api/scout":
                with QUEUE.cv:
                    job = plan_prepare(data)
                    if any(j.name == job.name and j.status in ("running", "queued") for j in QUEUE.jobs.values()):
                        raise ValueError("That match is already queued.")
                    return self.send_json(QUEUE.add(job).view())
            if path.startswith("/api/scout/") and path.endswith("/calibrate"):
                return self.send_json(calibrate(path.split("/")[3], data))
            if path.startswith("/api/scout/") and path.endswith(("/start", "/fuel")):
                with QUEUE.cv:
                    name = path.split("/")[3]
                    if any(j.name == name and j.status in ("running", "queued") for j in QUEUE.jobs.values()):
                        raise ValueError("That match is already queued.")
                    job = plan_fuel(name) if path.endswith("/fuel") else plan_scout(name, data)
                    return self.send_json(QUEUE.add(job).view())
            if path == "/api/share":
                z = make_share_zip(str(data.get("map", "")))
                if data.get("reveal", True):
                    reveal(z)
                return self.send_json({"zip": rel(z), "mb": round(z.stat().st_size / 1e6, 1)})
            if path == "/api/reveal":
                reveal(ROOT / str(data.get("path", "")))
                return self.send_json({"ok": True})
        except ValueError as e:
            return self.send_json({"error": str(e)}, 400)
        self.send_json({"error": "Unknown request"}, 404)


def serve(port=0):
    """Start the server on 127.0.0.1 (port 0 = any free port). Returns (server, url)."""
    restore_pending()
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(AppHandler, directory=str(UI)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/"
