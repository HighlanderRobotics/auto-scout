"""Align two match recordings by common audio and export their shared playback."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import correlate, stft


def fingerprint(samples):
    if len(samples) < 8000:
        raise ValueError("Need at least one second of sound")
    spectrum = abs(stft(samples, 8000, nperseg=400, noverlap=320)[2])[4:180]
    bands = np.log(spectrum + max(float(np.median(spectrum)) * .3, 1e-8))
    bands -= bands.mean(axis=1, keepdims=True)
    bands /= bands.std(axis=1, keepdims=True) + .01
    return np.diff(bands, axis=1)


def audio(path):
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-ac", "1", "-ar", "8000", "-f", "f32le", "-",
    ])
    return fingerprint(np.frombuffer(raw, np.float32))


def peak(a, b):
    scores = sum(correlate(y, x, method="fft") for x, y in zip(a, b))
    i = int(scores.argmax())
    strength = float((scores[i] - scores.mean()) / max(float(scores.std()), 1e-8))
    return i - a.shape[1] + 1, strength


def align(a, b):
    """Offsets in seconds, positive when the second camera starts earlier."""
    lag, strength = peak(a, b)
    start = max(0, -lag)
    stop = min(a.shape[1], b.shape[1] - lag)
    if strength < 8 or stop - start < 1200:
        raise ValueError("No reliable shared audio over at least 12 seconds")
    windows = []
    count = max(3, round((stop - start) / 3000))
    edges = np.linspace(start, stop, count + 1, dtype=int)
    for lo, hi in zip(edges, edges[1:]):
        shift, confidence = peak(a[:, lo:hi], b)
        windows.append(dict(start=float(lo / 100), offset=float((shift - lo) / 100),
                            strength=round(confidence, 2)))
    matched = [w for w in windows if abs(w["offset"] - lag / 100) <= .05 and w["strength"] >= 6]
    if len(matched) < math.ceil(count * 2 / 3):
        raise ValueError("Audio sections disagree, check for drift or cuts")
    return dict(offset=lag / 100, windows=windows)


def render(primary, secondary, offset, output):
    if not math.isfinite(offset):
        raise ValueError("Invalid offset")
    args = ["ffmpeg", "-n", "-hide_banner", "-loglevel", "error", "-stats_period", "10",
            "-progress", "pipe:1"]
    for path, seek in [(primary, -offset), (secondary, offset)]:
        args.extend(["-ss", str(max(0, seek)), "-i", str(path)])
    scale = "fps=30,scale=1280:720:force_original_aspect_ratio=decrease," \
            "pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1,setpts=PTS-STARTPTS"
    graph = f"[0:v]{scale}[a];[1:v]{scale}[b];[a][b]hstack=inputs=2:shortest=1[v]"
    subprocess.run(args + [
        "-filter_complex", graph, "-map", "[v]", "-map", "0:a:0?", "-map_metadata", "-1",
        "-map_chapters", "-1", "-shortest", "-c:v", "libx264", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(output),
    ], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("secondary", type=Path)
    parser.add_argument("--offset", type=float, help="Secondary time minus primary time in seconds")
    parser.add_argument("--output", type=Path, help="Optional new side-by-side MP4")
    args = parser.parse_args()
    result = (align(audio(args.primary), audio(args.secondary)) if args.offset is None
              else dict(offset=args.offset))
    print(json.dumps(result, indent=2), flush=True)
    if args.output:
        render(args.primary, args.secondary, result["offset"], args.output)
