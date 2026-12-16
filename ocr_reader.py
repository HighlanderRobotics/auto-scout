"""Local text reading (no API), with two interchangeable readers.

  apple  Apple Vision, through the compiled Swift tools in bin/ (macOS only).
  rapid  RapidOCR (PaddleOCR PP-OCR models) on PyTorch. Runs on macOS, Windows and Linux.

Both return the same rows the Swift tools print:
  read_team_numbers(dir)  -> [{"file", "team", "confidence"}]  one row per digit string on each *.jpg
  read_overlay_tokens(dir, x0, y0) -> yields {"file", "tokens": [{"t", "c", "x", "y", "h", "w"}]}
     x, y are token centers, h and w its size, in full-frame pixels (crop cut at x0, y0).

Pick a reader with the OCR_READER environment variable or the `reader` argument.
Default: apple on macOS, rapid everywhere else.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

READERS = ("apple", "rapid")


def default_reader():
    choice = os.environ.get("OCR_READER")
    if choice:
        if choice not in READERS:
            raise SystemExit(f"OCR_READER must be one of {READERS}, not {choice!r}")
        return choice
    return "apple" if sys.platform == "darwin" else "rapid"


def images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() == ".jpg")


# ------------------------------------------------------------------------------ rapid

_ENGINES = {}
# Text-finding image size, measured in runs/ocr_compare_v1 (DETAILS.md "Windows port: text readers").
# Bumpers: the default enlarges the short side to 736 px; small bumper digits need it (81 vs 65 of 118 right).
# Overlay: a 1120x230 strip. The default would enlarge it 3.2x (~25x slower, same text); no enlargement
# misses small team numbers (all six read on 36 of 60 images); 1.5x reads all six on 60 of 60.
# The 180-degree turn check is off: text here is upright, and it found no extra numbers.
SETTINGS = {
    "teams": {},
    "overlay": {"Det.limit_type": "min", "Det.limit_side_len": 345},
}


def rapid_engine(kind):
    """One RapidOCR engine per kind and process. Models (about 20 MB) download on first use."""
    if kind not in _ENGINES:
        from rapidocr import EngineType, RapidOCR
        torch = {f"{k}.engine_type": EngineType.TORCH for k in ("Det", "Cls", "Rec")}
        _ENGINES[kind] = RapidOCR(params={**torch, "Global.log_level": "error", "Global.use_cls": False, **SETTINGS[kind]})
    return _ENGINES[kind]


def rapid_lines(path, kind):
    """[(text, confidence, [x0, y0, x1, y1])] for one image, in its own pixels."""
    result = rapid_engine(kind)(str(path))
    if result.txts is None:
        return []
    out = []
    for text, score, quad in zip(result.txts, result.scores, result.boxes):
        xs, ys = [float(p[0]) for p in quad], [float(p[1]) for p in quad]
        out.append((text, float(score), [min(xs), min(ys), max(xs), max(ys)]))
    return out


# ------------------------------------------------------------------------------ apple

def apple_tool(name):
    from swift_tools import swift_tool
    return str(swift_tool(name))


# ------------------------------------------------------------------------------ API

def read_team_numbers(folder, reader=None):
    reader = reader or default_reader()
    if reader == "apple":
        result = subprocess.run([apple_tool("read_team_numbers"), str(Path(folder).resolve())], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("Apple Vision OCR failed: " + result.stderr[-1500:])
        return json.loads(result.stdout)
    rows = []
    for path in images(folder):
        for text, score, _ in rapid_lines(path, "teams"):
            # Same rule as the Swift tool: every run of digits in the best reading is one candidate.
            for word in re.findall(r"\d+", text):
                rows.append({"file": path.name, "team": word, "confidence": score})
    return rows


def read_overlay_tokens(folder, x0=0, y0=0, reader=None):
    reader = reader or default_reader()
    if reader == "apple":
        proc = subprocess.Popen([apple_tool("read_overlay_tokens"), str(folder), str(x0), str(y0), "1920", "1080"],
                                stdout=subprocess.PIPE, text=True)
        for line in proc.stdout:
            yield json.loads(line)
        if proc.wait():
            raise RuntimeError("Apple Vision overlay reader failed")
        return
    for path in images(folder):
        tokens = []
        for text, score, (a, b, c, d) in rapid_lines(path, "overlay"):
            tokens.append({"t": text, "c": score, "x": x0 + (a + c) / 2, "y": y0 + (b + d) / 2, "h": d - b, "w": c - a})
        yield {"file": path.name, "tokens": tokens}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("teams", "overlay"))
    ap.add_argument("folder")
    ap.add_argument("--reader", choices=READERS)
    ap.add_argument("--x0", type=float, default=0)
    ap.add_argument("--y0", type=float, default=0)
    a = ap.parse_args()
    if a.kind == "teams":
        print(json.dumps(read_team_numbers(a.folder, a.reader), indent=1))
    else:
        for row in read_overlay_tokens(a.folder, a.x0, a.y0, a.reader):
            print(json.dumps(row), flush=True)
