"""Capture public YouTube Live qualifications into the existing match queue."""
import csv
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from scout_match import ffmpeg, find_auto_start, read_overlay, missing_scoreboard, MATCH_S


def watch_url(value):
    url = urlsplit(value.strip())
    if url.scheme == "https" and url.netloc in ("www.youtube.com", "youtube.com", "youtu.be"):
        if url.netloc == "youtu.be":
            key = url.path[1:]
        elif url.path == "/watch":
            key = parse_qs(url.query).get("v", [""])[0]
        else:
            key = url.path[6:] if url.path.startswith("/live/") else ""
        if re.fullmatch(r"[a-zA-Z0-9_-]{11}", key):
            return "https://www.youtube.com/watch?v=" + key
    raise ValueError("Paste a public YouTube Live watch link, including its video ID.")


def resolve(url):
    result = subprocess.run([sys.executable, "-m", "yt_dlp", "--no-playlist", "--no-warnings",
                             "--match-filter", "is_live", "-f", "best[protocol^=m3u8][vcodec^=avc][height<=1080]",
                             "-g", watch_url(url)], capture_output=True, text=True, timeout=45)
    stream = result.stdout.strip()
    if result.returncode or not stream.startswith("https://") or "\n" in stream:
        raise ValueError("Cannot open this broadcast. Check that it is public, live and offers an HLS feed.")
    return stream


def identify(rows, schedule):
    """Require repeated match labels and independent roster evidence on each side."""
    auto = find_auto_start(rows)
    if auto is None:
        return None
    # A late join during the final 20s has the same countdown but no teleop reset.
    resets = [t for t, p, _ in rows if auto + 18 <= t <= auto + 34
              and 110 <= (p.get("clock") or 0) <= 140]
    if len(resets) < 2:
        return None
    window = [r for r in rows if auto - 4 <= r[0] <= auto + 14]
    votes = Counter()
    seen = {"blue": Counter(), "red": Counter()}
    for _, parsed, tokens in window:
        title = re.fullmatch(r"qualification\s+(\d+)\s+of\s+\d+", parsed.get("title") or "", re.I)
        if title:
            votes[int(title[1])] += 1
        for side in seen:
            seen[side].update({k["t"].strip() for k in tokens if 70 <= k["y"] <= 135
                               and 175 < abs(k["x"] - 960) < 540 and (k["x"] < 960) == (side == "blue")})
    if not votes:
        return None
    number, count = votes.most_common(1)[0]
    row = schedule.get(number)
    if not row or count < 2 or len(votes) != 1:
        return None
    if all(sum(seen[s][team] >= 2 for team in row[s]) >= 2 for s in seen):
        return number, auto


def capture(source, root, schedule, enqueue, status, stop):
    """Read only closed segments. Keep a rolling buffer while the GPU queue works."""
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        index = folder / "segments.csv"
        cmd = [ffmpeg(), "-nostdin", "-v", "error"]
        if str(source).startswith("https://"):
            cmd += ["-rw_timeout", "25000000", "-protocol_whitelist", "https,tls,tcp,crypto"]
        cmd += ["-i", str(source), "-map", "0:v:0", "-c:v", "copy", "-an", "-f", "segment",
                "-segment_time", "6", "-reset_timestamps", "1", "-segment_list", "segments.csv",
                "-segment_list_type", "csv", "%07d.ts"]
        proc = subprocess.Popen(cmd, cwd=folder, stderr=subprocess.DEVNULL)
        guard = None
        try:
            if sys.platform == "darwin":
                guard = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(proc.pid)])
            status("Watching for a qualification countdown")
            consumed = 0
            parts, rows = [], []
            active = None
            seen = set()
            while not stop.is_set():
                if shutil.disk_usage(root).free < 2 * 1024**3:
                    raise ValueError("Capture stopped with less than 2 GiB free. Free space before restarting.")
                closed = proc.poll() is not None
                lines = index.read_text().splitlines(keepends=True) if index.exists() else []
                if consumed >= len(lines) or not lines[consumed].endswith("\n"):
                    if closed:
                        if proc.returncode or not consumed:
                            raise ValueError("The feed stopped sending video. Check the stream and restart capture.")
                        status("Broadcast ended. Incomplete clips were skipped.")
                        return
                    stop.wait(0.5)
                    continue
                name, begin, end = next(csv.reader([lines[consumed]]))
                consumed += 1
                begin, end = float(begin), float(end)
                part = folder / name
                parts.append((begin, end, part))
                if active is None:
                    rows.extend((t + begin, p, tokens) for t, p, tokens in
                                read_overlay(part, folder, tag="live"))
                    rows = [r for r in rows if r[0] >= end - 60]
                    found = identify(rows, schedule)
                    if found and found[0] not in seen:
                        active = found
                        status(f"Recording QM{active[0]}")
                    elif missing_scoreboard(rows):
                        status("No scoreboard visible. Waiting for the next match.")
                    else:
                        status("Watching for a verified qualification countdown")
                keep = active[1] - 4 if active else end - 64
                while parts and parts[0][1] <= keep:
                    parts.pop(0)[2].unlink(missing_ok=True)
                if active and end >= active[1] + MATCH_S + 4:
                    number, start = active
                    if parts and 0 <= start - parts[0][0] <= 15 and not stop.is_set():
                        clip = root / (uuid.uuid4().hex + ".mp4")
                        manifest = folder / "clip.txt"
                        manifest.write_text("".join(f"file {p.name}\n" for _, _, p in parts))
                        subprocess.run([ffmpeg(), "-nostdin", "-v", "error", "-f", "concat",
                                        "-safe", "1", "-i", str(manifest), "-c", "copy",
                                        str(clip)], check=True, timeout=60)
                        if not enqueue(schedule[number], clip):
                            clip.unlink()
                        seen.add(number)
                    active, rows = None, []
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if guard:
                if guard.poll() is None:
                    guard.terminate()
                guard.wait(timeout=5)


class Monitor:
    def __init__(self):
        self.thread = None
        self.stop = threading.Event()
        self.message = ""
        self.count = 0
        self.lock = threading.Lock()

    def view(self):
        return dict(active=bool(self.thread and self.thread.is_alive()), message=self.message, count=self.count)

    def start(self, url, root, schedule, enqueue):
        url = watch_url(url)
        if not schedule:
            raise ValueError("Load a schedule with complete qualification rosters first.")

        def submit(row, path):
            if enqueue(row, path):
                self.count += 1
                return True
            return False

        def run():
            try:
                stream = resolve(url)
                if not self.stop.is_set():
                    capture(stream, root, schedule, submit, lambda s: setattr(self, "message", s), self.stop)
            except ValueError as exc:
                self.message = str(exc)
            except (OSError, subprocess.SubprocessError, RuntimeError, SystemExit):
                self.message = "Capture failed. Check FFmpeg, local OCR, disk space and the stream link."
            finally:
                if self.stop.is_set():
                    self.message = "Capture stopped. Queued matches will keep processing."

        with self.lock:
            if self.view()["active"]:
                raise ValueError("Stop the current broadcast first.")
            self.message, self.count = "Connecting to YouTube Live…", 0
            self.stop.clear()
            self.thread = threading.Thread(target=run, daemon=True)
            self.thread.start()
