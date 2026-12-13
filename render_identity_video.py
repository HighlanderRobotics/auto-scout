"""Labeled video of consistent_ids.py predictions: each box shows its team, colored by alliance.

Unknown boxes are thin and grey. A team strip at the top shows which teams are named in this frame.
Optional --reference draws checked boxes (green, thin) so a viewer can see agreement directly.
No API calls. Usage:
  .venv/bin/python render_identity_video.py --match CFG --predictions RUN/predictions --out RUN/identity.mp4 [--start S --end S]
"""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2

from consistent_ids import ROOT, frame_files, load_match


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--match", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--end", type=float, default=1e9)
    p.add_argument("--width", type=int, default=1280)
    a = p.parse_args()
    cfg = load_match(a.match)
    ffmpeg = shutil.which("ffmpeg") or str(ROOT / ".venv/bin/ffmpeg")
    tmp = Path(tempfile.mkdtemp(prefix="identity_video_"))
    n = 0
    x1, y1, x2, y2 = cfg["crop"]
    try:
        for index, path in frame_files(cfg):
            t = cfg["t0"] + index / cfg["fps"]
            if not a.start <= t <= a.end:
                continue
            pfile = a.predictions / f"{path.stem}.json"
            robots = json.loads(pfile.read_text())["robots"] if pfile.exists() else []
            image = cv2.imread(str(path))
            if a.reference and (a.reference / f"{path.stem}.json").exists():
                for r in json.loads((a.reference / f"{path.stem}.json").read_text())["robots"]:
                    if r.get("visible", True):
                        b = list(map(int, r["box"]))
                        cv2.rectangle(image, b[:2], b[2:], (0, 220, 0), 1)
            for r in robots:
                b = list(map(int, r["box"]))
                team = r["team"]
                if team == "unknown":
                    cv2.rectangle(image, b[:2], b[2:], (160, 160, 160), 1)
                    continue
                color = (40, 40, 230) if team in cfg["red"] else (230, 120, 20)
                cv2.rectangle(image, b[:2], b[2:], color, 4)
                (tw, th), _ = cv2.getTextSize(team, cv2.FONT_HERSHEY_DUPLEX, 1.3, 3)
                ty = max(th + 8, b[1] - 6)
                cv2.rectangle(image, (b[0], ty - th - 8), (b[0] + tw + 10, ty + 4), color, -1)
                cv2.putText(image, team, (b[0] + 5, ty - 2), cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 255), 3)
            view = image[y1:y2, x1:x2]
            named = sorted({r["team"] for r in robots if r["team"] != "unknown"})
            cv2.putText(view, f"t={t:6.1f}s  named: {' '.join(named) or '-'}", (12, 34), cv2.FONT_HERSHEY_DUPLEX, 1.0,
                        (255, 255, 255), 2)
            scale = a.width / view.shape[1]
            cv2.imwrite(str(tmp / f"r_{n:05d}.jpg"), cv2.resize(view, None, fx=scale, fy=scale), [cv2.IMWRITE_JPEG_QUALITY, 88])
            n += 1
        subprocess.run([ffmpeg, "-v", "error", "-y", "-framerate", str(cfg["fps"]), "-i", str(tmp / "r_%05d.jpg"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        str(a.out)], check=True)
        print(f"wrote {n} frames to {a.out}")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
