"""Run a private localhost instance of Lovat's optional native scoreboard reader."""
import http.client
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time
import tempfile

TOOLS = Path(__file__).resolve().parent / "bin" / "lovat"
BINARY = TOOLS / ("lovat-ocr-service.exe" if os.name == "nt" else "lovat-ocr-service")
TEMPLATE = TOOLS / "scoreboard-2026-casnf.json"


def extract(video, teams, title):
    template = json.loads(TEMPLATE.read_text())
    # The 2026 California regional feed has blue on the left, red on the right.
    if template.get("version") == "first-2026-casnf-v1":
        template.update(bluePoints=[780/1920, 68/1080, 130/1920, 60/1080],
                        redPoints=[1010/1920, 68/1080, 130/1920, 60/1080])
    metadata = dict(template=template, expectedTeams=list(map(int, teams)),
                    expectedMatchLabel=title)
    token = secrets.token_hex(32)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = dict(os.environ, OCR_SERVICE_TOKEN=token, PORT=str(port), OCR_BIND_HOST="127.0.0.1")
    if sys.platform == "darwin":
        env["PATH"] = env.get("PATH", "") + ":/opt/homebrew/bin:/usr/local/bin"
    service = subprocess.Popen([str(BINARY)], env=env)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        for _ in range(100):
            if service.poll() is not None:
                raise RuntimeError("Lovat OCR failed to start")
            try:
                conn.connect()
                break
            except ConnectionRefusedError:
                time.sleep(.1)
        else:
            raise RuntimeError("Lovat OCR startup timed out")
        marker = secrets.token_hex(20)
        prefix = (f'--{marker}\r\nContent-Disposition: form-data; name="metadata"\r\n\r\n'
                  f'{json.dumps(metadata)}\r\n--{marker}\r\n'
                  'Content-Disposition: form-data; name="video"; filename="match.mp4"\r\n'
                  'Content-Type: video/mp4\r\n\r\n').encode()
        suffix = f"\r\n--{marker}--\r\n".encode()
        conn.putrequest("POST", "/extract")
        conn.putheader("Authorization", "Bearer " + token)
        conn.putheader("Content-Type", "multipart/form-data; boundary=" + marker)
        conn.putheader("Content-Length", str(len(prefix) + video.stat().st_size + len(suffix)))
        conn.endheaders()
        conn.send(prefix)
        with video.open("rb") as f:
            conn.send(f)
        conn.send(suffix)
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"Lovat OCR HTTP {response.status}: {data[:160]!r}")
        result = json.loads(data)
        if not all(result["channels"].get(side) for side in ("blue", "red")):
            raise ValueError("Missing Lovat fuel channels")
        return result
    finally:
        conn.close()
        service.terminate()
        try:
            service.wait(timeout=10)
        except subprocess.TimeoutExpired:
            service.kill()
            service.wait()


def run(folder, key, video_id, teams):
    meta = json.loads((folder / "match.json").read_text())
    from scout_match import ffmpeg
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        video = folder / "video.mp4"
        if video.stat().st_size > 96 * 1024**2:
            # Native upload limit is 96 MiB. Leave the original video untouched.
            small = Path(tmp) / "scoreboard.mp4"
            subprocess.run([ffmpeg(), "-v", "error", "-i", str(video), "-an", "-vf",
                            "fps=10,scale=1280:720", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "18", "-maxrate", "2500k", "-bufsize", "4M", str(small)], check=True)
            video = small
        if video.stat().st_size > 96 * 1024**2:
            raise ValueError("Video too long for the Lovat OCR service")
        result = extract(video, teams, meta["title"])
    result.update(matchKey=key, videoKey=video_id)
    (folder / "lovat.json").write_text(json.dumps(result))
    print("Lovat samples", {k: len(v) for k, v in result["channels"].items()})


if __name__ == "__main__":
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:])
