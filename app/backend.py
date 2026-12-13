"""Auto Scout desktop app backend: a small local HTTP server (127.0.0.1 only).

Serves the UI (app/ui), run artifacts (runs/, with byte ranges so videos seek) and a JSON API that
starts the local pipeline as subprocesses, one job at a time, and reports progress. Plain standard
library plus the repo's own scripts, so it runs the same way on macOS, Windows and Linux.
No Claude API calls are made by any step the app starts.
"""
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
from serve_runs import RunHandler  # noqa: E402

UI = ROOT / "app" / "ui"
RUNS = ROOT / "runs"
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
    for p in sorted((ROOT / "configs").glob("*camera*.json")):
        try:
            c = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if "image_points" in c:
            out.append({"path": rel(p), "name": c.get("name", p.stem), "landmarks": len(c["image_points"])})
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
        data = read_json(p / "paths.json") if html.is_file() else None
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

class Job:
    def __init__(self, name, steps, meta):
        self.id = uuid.uuid4().hex[:10]
        self.name, self.meta = name, meta
        self.steps = [{"title": t, "cmd": c, "status": "pending", "started": None, "ended": None} for t, c in steps]
        self.status, self.error, self.created = "queued", None, time.time()
        self.log_path = LOGS / f"app_{name}.log"
        self.proc = None
        self.cancelled = False
        self.lock = threading.Lock()

    def view(self, tail=120):
        lines = []
        if self.log_path.is_file():
            with self.log_path.open("r", errors="replace") as f:
                lines = f.readlines()[-tail:]
        return {"id": self.id, "name": self.name, "meta": self.meta, "status": self.status, "error": self.error,
                "created": self.created, "log": "".join(lines), "log_path": rel(self.log_path),
                "steps": [{k: s[k] for k in ("title", "status", "started", "ended")} for s in self.steps]}

    def run(self):
        LOGS.mkdir(exist_ok=True)
        self.status = "running"
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=str(ROOT))
        with self.log_path.open("a") as log:
            for step in self.steps:
                if self.cancelled:
                    step["status"] = "skipped"
                    continue
                step["status"], step["started"] = "running", time.time()
                log.write(f"\n=== {step['title']} ===\n$ {' '.join(step['cmd'])}\n")
                log.flush()
                with self.lock:
                    self.proc = subprocess.Popen(step["cmd"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                code = self.proc.wait()
                step["ended"] = time.time()
                if self.cancelled:
                    step["status"] = "cancelled"
                    continue
                if code != 0:
                    step["status"], self.status = "failed", "failed"
                    self.error = f"{step['title']} stopped with exit code {code}. See the log for details."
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
        with self.lock:
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()


class JobQueue:
    """Runs one job at a time (the steps share the GPU)."""

    def __init__(self):
        self.jobs, self.order = {}, []
        self.cv = threading.Condition()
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
                while not any(self.jobs[i].status == "queued" for i in self.order):
                    self.cv.wait()
                job = next(self.jobs[i] for i in self.order if self.jobs[i].status == "queued")
            try:
                job.run()
            except Exception as e:  # keep the queue alive; report on the job
                job.status, job.error = "failed", f"{type(e).__name__}: {e}"

    def busy(self):
        return any(j.status in ("queued", "running") for j in self.jobs.values())


QUEUE = JobQueue()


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
        steps += [("Track robots and read bumpers", [py, "-u", "consistent_ids.py", "local", "--match", m, "--out", rel_new(ids_dir)]),
                  ("Name every robot", [py, "-u", "consistent_ids.py", "solve", "--match", m, "--out", rel_new(ids_dir)])]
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
    for folder in (job.meta["ids_run"], job.meta["map"]):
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


# ---------------------------------------------------------------- HTTP

class AppHandler(RunHandler):
    """/api/* JSON, /runs/* artifacts, everything else from app/ui."""

    def log_message(self, *args):
        pass

    def translate_path(self, path):
        p = unquote(urlparse(path).path)
        base, rest = (RUNS, p[len("/runs/"):]) if p.startswith("/runs/") else (UI, p.lstrip("/") or "index.html")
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
        if path == "/api/state":
            return self.send_json({"matches": list_matches(), "calibrations": list_calibrations(),
                                   "videos": list_videos(), "identity_runs": list_identity_runs(),
                                   "maps": list_maps(), "platform": platform.system(), "busy": QUEUE.busy(),
                                   "jobs": [QUEUE.jobs[i].view(tail=0) for i in reversed(QUEUE.order)]})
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
            if path == "/api/jobs":
                return self.send_json(QUEUE.add(plan_job(data)).view())
            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                job = QUEUE.jobs.get(path.split("/")[3])
                if job:
                    job.cancel()
                return self.send_json({"ok": True})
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
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(AppHandler, directory=str(UI)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/"
