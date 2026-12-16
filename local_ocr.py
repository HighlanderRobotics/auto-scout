"""Local OCR for the match overlay and batches of robot bumpers. No hosted services."""
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

# Each 960x960 sheet holds 60 separate crops. Leave a dark border between cells.
COMPACT = (160, 96, 6, 10)
DETAIL = (256, 160, 4, 6)
PAD = 6


def backend():
    name = os.getenv("AUTO_SCOUT_OCR", "auto").lower()
    if name == "auto":
        return "vision" if sys.platform == "darwin" else "rapid"
    if name not in ("vision", "vision-single", "rapid"):
        raise ValueError("AUTO_SCOUT_OCR must be auto, vision, vision-single or rapid")
    return name


@lru_cache(maxsize=1)
def _rapid():
    try:
        import onnxruntime as ort
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:
        raise RuntimeError("Install requirements-ocr.txt for portable Auto Scout OCR") from exc
    cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    if cuda and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    # Preserve the input resolution. The default scales the short edge up to 736 px.
    engine = RapidOCR(use_cls=False, det_limit_type="max", det_use_cuda=cuda, rec_use_cuda=cuda,
                      intra_op_num_threads=3, inter_op_num_threads=1)
    # Provider availability alone doesn't guarantee that the CUDA libraries loaded.
    sessions = engine.text_det.infer.session, engine.text_rec.session.session
    providers = [session.get_providers()[0] for session in sessions]
    print(f"RapidOCR detector / recognizer: {' / '.join(providers)}", flush=True)
    return engine


def _tokens(rows, x0, y0):
    tokens = []
    for box, text, confidence in rows or []:
        xs, ys = zip(*box)
        tokens.append(dict(t=text, c=float(confidence), x=x0 + (min(xs) + max(xs)) / 2,
                           y=y0 + (min(ys) + max(ys)) / 2, w=max(xs) - min(xs), h=max(ys) - min(ys)))
    return tokens


def read_tokens(folder, x0=0, y0=0):
    """Return one record per JPEG in filename order, with full-frame coordinates."""
    files = sorted(folder.glob("*.jpg"))
    if not files:
        return
    if backend() == "rapid":
        import cv2
        engine = _rapid()
        last = time.monotonic()
        for i, path in enumerate(files, 1):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unreadable OCR image: {path}")
            rows, _ = engine(image)
            yield dict(file=path.name, tokens=_tokens(rows, x0, y0))
            if time.monotonic() - last >= 20:
                print(f"OCR {i}/{len(files)} images", flush=True)
                last = time.monotonic()
        return

    from swift_tools import swift_tool
    cmd = [str(swift_tool("read_overlay_tokens")), str(folder.resolve()), str(x0), str(y0), "1920", "1080"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        last = time.monotonic()
        for i, path in enumerate(files, 1):
            line = proc.stdout.readline()
            if not line or (record := json.loads(line))["file"] != path.name:
                raise RuntimeError(f"Missing or out-of-order Vision result for {path.name}")
            yield record
            if time.monotonic() - last >= 20:
                print(f"OCR {i}/{len(files)} images", flush=True)
                last = time.monotonic()
        if proc.wait():
            raise RuntimeError(f"Vision failed with status {proc.returncode}")


def read_bumpers(folder, roster=()):
    """Read a compact grid first. Retry at larger scale when a roster number lacks support."""
    if backend() == "vision-single":
        from swift_tools import swift_tool
        result = subprocess.run([str(swift_tool("read_team_numbers")), str(folder.resolve())],
                                capture_output=True, text=True, check=True)
        return json.loads(result.stdout)

    return read_crops(sorted(folder.glob("*.jpg")), roster)


def read_crops(files, roster):
    """Files are paths or references into one job-local compressed buffer."""
    if not files:
        return []
    if not roster:
        return _read_grid(files, DETAIL)
    reads = _read_grid(files, COMPACT)
    # Count distinct crops. Seeing the same number twice in one image isn't corroboration.
    counts = Counter(team for _, team in {(r["file"], r["team"]) for r in reads if r["confidence"] >= .5})
    weak = sorted(team for team in roster if counts[team] < 3)
    if not weak:
        return reads
    print(f"Retrying at higher resolution for sparse roster reads: {', '.join(weak)}", flush=True)
    best = {}
    for row in reads + _read_grid(files, DETAIL):
        key = row["file"], row["team"]
        if key not in best or row["confidence"] > best[key]["confidence"]:
            best[key] = row
    return list(best.values())


def _cell(token, layout):
    """Drop text that spans robot boundaries or is centered in the gutter."""
    width, height, cols, rows = layout
    x, y = token["x"], token["y"]
    col, row = int(x // width), int(y // height)
    if not (0 <= col < cols and 0 <= row < rows):
        return None
    dx, dy = x - col * width, y - row * height
    if min(dx, width - dx) < max(PAD, token["w"] / 2):
        return None
    if min(dy, height - dy) < max(PAD, token["h"] / 2):
        return None
    return row * cols + col


class BufferedCrop:
    """A JPEG range in a bounded spool shared by both OCR layouts."""
    def __init__(self, spool, name, jpeg):
        self.name = name
        self.spool = spool
        self.start = spool.tell()
        self.size = spool.write(jpeg)

    def decode(self):
        import cv2
        import numpy as np
        self.spool.seek(self.start)
        return cv2.imdecode(np.frombuffer(self.spool.read(self.size), np.uint8), cv2.IMREAD_COLOR)


def _read_grid(files, layout):
    import cv2
    import numpy as np

    width, height, cols, rows = layout
    size = cols * rows
    reads = []
    with TemporaryDirectory(prefix="bumper-") as tmp:
        for start in range(0, len(files), size):
            sheet = np.zeros((rows * height, cols * width, 3), dtype=np.uint8)
            for i, path in enumerate(files[start:start + size]):
                image = path.decode() if isinstance(path, BufferedCrop) else cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"Unreadable robot crop: {path}")
                lower = image[int(image.shape[0] * .34):]
                x, y = (i % cols) * width, (i // cols) * height
                sheet[y+PAD:y+height-PAD, x+PAD:x+width-PAD] = cv2.resize(
                    lower, (width - 2 * PAD, height - 2 * PAD))
            if not cv2.imwrite(str(Path(tmp) / f"{start:08d}.jpg"), sheet):
                raise OSError("Failed to write bumper OCR batch")
        for record in read_tokens(Path(tmp)):
            start = int(Path(record["file"]).stem)
            for token in record["tokens"]:
                cell = _cell(token, layout)
                if cell is None or start + cell >= len(files):
                    continue
                for digits in re.findall(r"\d+", token["t"]):
                    reads.append(dict(file=files[start + cell].name, team=digits, confidence=token["c"]))
    return reads
