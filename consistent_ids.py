"""Consistent team identity: local tracklets + sparse Claude keyframe naming + global assignment.

Stages (each writes into one run folder; reruns reuse finished stages):
  local  - detector + ByteTrack -> tracklets.json; batched bumper OCR + bumper color ->
           evidence.json; per-match appearance embedding (identity_metric.py). All free.
  label  - optional: Claude names numbered boxes on sparse keyframes -> keyframes_*/ (PAID, capped)
  solve  - identity_solver.py: cut tracklets where they jump robots and name every piece at once
           under one-team-per-robot rules -> predictions/f_XXXX.json (answer-key format), free

See DETAILS.md "Consistent team identity" for commands and measured results.
"""
import argparse
import base64
import hashlib
import io
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".venv/ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv/matplotlib"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_match(path):
    """Match config: frames folder, timing, crop, roster with alliances, optional robot looks."""
    cfg = json.loads(Path(path).read_text())
    for key in ("frames", "t0", "fps", "crop", "red", "blue"):
        if key not in cfg:
            raise SystemExit(f"match config needs {key}")
    if len(cfg["red"]) != 3 or len(cfg["blue"]) != 3 or set(cfg["red"]) & set(cfg["blue"]):
        raise SystemExit("match config needs three distinct red and three distinct blue teams")
    cfg["alliance"] = {t: "red" for t in cfg["red"]} | {t: "blue" for t in cfg["blue"]}
    cfg["teams"] = cfg["blue"] + cfg["red"]
    return cfg


def frame_files(cfg):
    files = sorted(Path(cfg["frames"]).glob("f_*.jpg"))
    start, end = cfg.get("first_frame", 0), cfg.get("last_frame", len(files) - 1)
    return [(i, files[i]) for i in range(start, min(end, len(files) - 1) + 1)]


def frame_time(cfg, index):
    return round(cfg["t0"] + index / cfg["fps"], 3)


# --------------------------------------------------------------------------- track
def stage_track(cfg, out, weights, device):
    target = out / "tracklets.json"
    if target.exists():
        return json.loads(target.read_text())
    from ultralytics import YOLO
    import torch
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    from field_guard import from_config
    guard = from_config(cfg)
    model = YOLO(str(weights))
    # Save detector output before ByteTrack filters out unconfirmed boxes.
    # Snapshots must be independent of the tracker's in-place result updates.
    captured = None

    def capture(predictor):
        nonlocal captured
        if guard:
            guard.filter_result(predictor.results[0], index, cfg["crop"])
        boxes = predictor.results[0].boxes
        if boxes is not None and boxes.id is None:
            captured = boxes.data[:, :5].cpu().tolist()

    model.add_callback("on_predict_postprocess_end", capture)
    tracker = out / "bytetrack.yaml"
    # Short buffer and strict matching keep tracklets pure; the solver re-joins them.
    tracker.write_text("tracker_type: bytetrack\ntrack_high_thresh: 0.3\ntrack_low_thresh: 0.1\n"
                       f"new_track_thresh: 0.4\ntrack_buffer: {cfg['fps']}\nmatch_thresh: 0.8\nfuse_score: true\n")
    x1, y1, x2, y2 = cfg["crop"]
    frames, last = [], time.time()
    files = frame_files(cfg)
    for n, (index, path) in enumerate(files):
        image = cv2.imread(str(path))
        roi = image[y1:y2, x1:x2]
        captured = None
        result = model.track(roi, persist=True, tracker=str(tracker.resolve()), device=device, imgsz=960,
                             conf=.1, verbose=False)[0]
        robots = []
        if result.boxes is not None and result.boxes.id is not None:
            for box, ident, conf in zip(result.boxes.xyxy.tolist(), result.boxes.id.tolist(), result.boxes.conf.tolist()):
                bx = [round(box[0] + x1, 1), round(box[1] + y1, 1), round(box[2] + x1, 1), round(box[3] + y1, 1)]
                robots.append({"track": int(ident), "box": bx, "confidence": round(conf, 4)})
        frames.append({"index": index, "t": frame_time(cfg, index), "frame": path.name, "robots": robots})
        if captured is not None:
            frames[-1]["detections"] = detector_candidates(image, cfg["crop"], captured)
        if time.time() - last > 20:
            log(f"track {n + 1}/{len(files)} frames"); last = time.time()
    data = {"weights": str(weights), "weights_sha256": hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
            "detector": {"crop": cfg["crop"], "imgsz": 960, "conf": .1,
                         "frames": str(Path(cfg["frames"]).resolve())},
            "frames": frames}
    if guard:
        data["detector"]["field_rejections"] = dict(guard.rejected)
        log(f"field filter removed {dict(guard.rejected)} candidates before tracking")
    target.write_text(json.dumps(data))
    log(f"track done: {len(frames)} frames, {len({r['track'] for f in frames for r in f['robots']})} raw track ids")
    return data


def crop_box(image, box, pad=0.08):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    return image[y1:y2, x1:x2]


# --------------------------------------------------------------------------- local evidence
def bumper_alliance(crop):
    """Red/blue pixel share in the lower half (bumpers). Returns (alliance or None, share)."""
    hsv = cv2.cvtColor(crop[crop.shape[0] // 2:], cv2.COLOR_BGR2HSV)
    sat = (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 60)
    red = int((((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170)) & sat).sum())
    blue = int(((hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 128) & sat).sum())
    total = red + blue
    if total < 30:
        return None, 0.0
    share = max(red, blue) / total
    return ("red" if red > blue else "blue"), round(share, 3)


def detector_candidates(image, crop, detections):
    x, y = crop[:2]
    out = []
    for left, top, right, bottom, confidence in detections:
        box = [left + x, top + y, right + x, bottom + y]
        alliance, share = bumper_alliance(crop_box(image, box))
        out.append(dict(box=box, confidence=confidence, alliance=alliance, share=share))
    return out


def stage_evidence(cfg, out, tracks, appearance=None):
    """Prepare color, bumper and optional appearance inputs with one decode per frame."""
    from concurrent.futures import ThreadPoolExecutor
    from tempfile import SpooledTemporaryFile
    import local_ocr
    from identity_metric import appearance_crop

    target = out / "evidence.json"
    if target.exists():
        if appearance is not None:
            raise ValueError("Cached evidence cannot populate appearance inputs")
        return json.loads(target.read_text())
    by_name = {p.name: p for _, p in frame_files(cfg)}
    singles = local_ocr.backend() == "vision-single"
    crops_dir = out / "ocr_crops"
    if singles:
        crops_dir.mkdir(exist_ok=True)
    frames, offset = [], 0
    for fi, frame in enumerate(tracks["frames"]):
        if frame["robots"]:
            frames.append((fi, frame, offset))
            offset += len(frame["robots"])

    def process(item):
        fi, frame, first = item
        image = cv2.imread(str(by_name[frame["frame"]]))
        if image is None:
            raise ValueError(f"Could not decode {frame['frame']}")
        encoded = []
        for ri, robot in enumerate(frame["robots"]):
            if appearance is not None:
                appearance[first + ri] = appearance_crop(image, robot["box"])
            crop = crop_box(image, robot["box"], pad=0.05)
            if not crop.size:
                continue
            alliance, share = bumper_alliance(crop)
            color = dict(fi=fi, ri=ri, kind="color", alliance=alliance, share=share)
            scale = min(4, 1000 / max(crop.shape[:2]))
            enlarged = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            ok, jpeg = cv2.imencode(".jpg", enlarged)
            if not ok:
                raise OSError("Could not encode robot crop")
            encoded.append((color, f"d{fi:05d}_{ri:02d}.jpg", jpeg))
        return encoded

    rows, manifest, files = [], {}, []
    with SpooledTemporaryFile(max_size=96 * 1024**2) as spool:
        # Native OpenCV releases the GIL. Drain in frame order to preserve cell placement.
        with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
            for start in range(0, len(frames), 32):
                for group in pool.map(process, frames[start:start + 32]):
                    for color, name, jpeg in group:
                        rows.append(color)
                        manifest[name] = color["fi"], color["ri"]
                        if singles:
                            (crops_dir / name).write_bytes(jpeg)
                        else:
                            files.append(local_ocr.BufferedCrop(spool, name, jpeg))
        log(f"evidence: reading {len(manifest)} crops with local {local_ocr.backend()} OCR (no API)")
        reads = (local_ocr.read_bumpers(crops_dir, cfg["teams"]) if singles else
                 local_ocr.read_crops(sorted(files, key=lambda f: f.name), cfg["teams"]))
    for row in reads:
        fi, ri = manifest[row["file"]]
        rows.append({"fi": fi, "ri": ri, "kind": "ocr", "text": row["team"], "confidence": round(row["confidence"], 3)})
    target.write_text(json.dumps(rows))
    log(f"evidence done: {sum(r['kind'] == 'ocr' for r in rows)} OCR digit strings")
    return rows


# --------------------------------------------------------------------------- label (paid)
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}


class Ledger:
    """Shared spend file for this experiment. Refuses a call that could pass the cap."""

    def __init__(self, path, cap):
        self.path, self.cap = Path(path), cap
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"calls": [], "spent": 0.0}

    def reserve_ok(self, estimate):
        return self.data["spent"] + estimate <= self.cap

    def record(self, model, usage, label):
        pin, pout = PRICES[model]
        cost = usage.input_tokens * pin / 1e6 + usage.output_tokens * pout / 1e6
        self.data["calls"].append({"model": model, "in": usage.input_tokens, "out": usage.output_tokens,
                                   "cost": round(cost, 6), "label": label, "time": time.time()})
        self.data["spent"] = round(self.data["spent"] + cost, 6)
        self.path.write_text(json.dumps(self.data, indent=1))
        return cost


def api_key():
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("CLAUDE_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit("CLAUDE_API_KEY not found in .env")


def jpeg_block(image, quality=88):
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.tobytes()).decode()}}


def marked_view(image, robots, crop, scale):
    """Field view with numbered boxes, plus a strip of enlarged numbered crops."""
    x1, y1, x2, y2 = crop
    view = image[y1:y2, x1:x2].copy()
    for k, r in enumerate(robots, 1):
        bx = [int(r["box"][0] - x1), int(r["box"][1] - y1), int(r["box"][2] - x1), int(r["box"][3] - y1)]
        cv2.rectangle(view, (bx[0], bx[1]), (bx[2], bx[3]), (0, 255, 255), 2)
        label = str(k)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        ty = max(th + 4, bx[1] - 4)
        cv2.rectangle(view, (bx[0], ty - th - 4), (bx[0] + tw + 6, ty + 2), (0, 0, 0), -1)
        cv2.putText(view, label, (bx[0] + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    tiles = []
    for k, r in enumerate(robots, 1):
        c = crop_box(image, r["box"], pad=0.15)
        s = 220 / max(c.shape[:2])
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        tile = np.zeros((250, 230, 3), np.uint8)
        tile[28:28 + c.shape[0], 5:5 + c.shape[1]] = c
        cv2.putText(tile, str(k), (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(tile)
    rows = [np.concatenate(tiles[i:i + 6] + [np.zeros((250, 230, 3), np.uint8)] * (6 - len(tiles[i:i + 6])), axis=1)
            for i in range(0, len(tiles), 6)]
    strip = np.concatenate(rows, axis=0) if rows else None
    return view, strip


LABEL_SYSTEM = """You identify FRC robots in a broadcast frame of a 2026 REBUILT match.
Each detected object has a yellow number on the field image. Below it, the same numbers show enlarged close crops.
Roster: blue alliance (blue bumpers) {blue}; red alliance (red bumpers) {red}. Each team appears at most once.
{looks}
For every number, decide which team it is, or "not_robot" (person, hub, field element, display, fuel pile, duplicate box),
or "unsure" if you cannot tell. Bumper color settles the alliance. Use bumper digits when readable, otherwise the
robot's look. Do not guess: "unsure" is better than a wrong team. Never give the same team to two numbers."""


def label_schema(teams):
    return {"type": "object", "additionalProperties": False, "required": ["boxes"], "properties": {
        "boxes": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                             "required": ["n", "team", "evidence", "confidence"], "properties": {
                "n": {"type": "integer"},
                "team": {"type": "string", "enum": list(teams) + ["not_robot", "unsure"]},
                "evidence": {"type": "string", "enum": ["bumper_digits", "appearance", "elimination", "none"]},
                "confidence": {"type": "number"}}}}}}


def keyframe_indices(tracks, every_s, fps):
    step = max(1, round(every_s * fps))
    return [fi for fi in range(0, len(tracks["frames"]), step) if tracks["frames"][fi]["robots"]]


def stage_label(cfg, out, tracks, model, every_s, cap, execute, ledger_path, effort, window=None, tag=""):
    folder = out / f"keyframes_{model.split('-')[1]}_{every_s:g}s{tag}"
    folder.mkdir(exist_ok=True)
    picks = keyframe_indices(tracks, every_s, cfg["fps"])
    if window:
        picks = [fi for fi in picks if window[0] <= tracks["frames"][fi]["t"] <= window[1]]
    todo = [fi for fi in picks if not (folder / f"{tracks['frames'][fi]['frame'][:-4]}.json").exists()]
    pin, pout = PRICES[model]
    per_call = 4500 * pin / 1e6 + 900 * pout / 1e6   # conservative (images + reasoning)
    log(f"label: {len(picks)} keyframes every {every_s}s with {model}; {len(todo)} not cached; "
        f"estimate ${per_call * len(todo):.2f}")
    if todo and not execute:
        log("dry run: pass --execute to make paid calls"); return folder
    import anthropic
    client = anthropic.Anthropic(api_key=api_key())
    ledger = Ledger(ledger_path, cap)
    looks = ""
    if cfg.get("looks"):
        looks = "How each robot looks:\n" + "\n".join(f"- {t}: {d}" for t, d in json.loads(Path(cfg["looks"]).read_text()).items())
    system = LABEL_SYSTEM.format(blue=", ".join(cfg["blue"]), red=", ".join(cfg["red"]), looks=looks)
    schema = label_schema(cfg["teams"])
    by_name = {p.name: p for _, p in frame_files(cfg)}
    last = time.time()
    for n, fi in enumerate(todo):
        frame = tracks["frames"][fi]
        if not ledger.reserve_ok(per_call * 2):
            log(f"label: cap ${cap} reached after {n} calls; stopping"); break
        image = cv2.imread(str(by_name[frame["frame"]]))
        view, strip = marked_view(image, frame["robots"], cfg["crop"], cfg.get("label_scale", 0.8))
        content = [{"type": "text", "text": f"Field view (t={frame['t']:.1f} s):"}, jpeg_block(view)]
        if strip is not None:
            content += [{"type": "text", "text": "Enlarged crops, same numbers:"}, jpeg_block(strip)]
        content.append({"type": "text", "text": f"Name every number 1-{len(frame['robots'])}."})
        output_config = {"format": {"type": "json_schema", "schema": schema}}
        if effort and not model.startswith("claude-haiku"):
            output_config["effort"] = effort
        for attempt in range(3):
            try:
                response = client.messages.create(model=model, max_tokens=8000, system=system,
                                                  output_config=output_config,
                                                  messages=[{"role": "user", "content": content}])
                break
            except Exception as error:  # network/overload: back off, keep the key out of logs
                log(f"label retry {attempt + 1}: {type(error).__name__}: {str(error)[:300]}"); time.sleep(5 * (attempt + 1))
        else:
            log("label: giving up on this frame"); continue
        cost = ledger.record(model, response.usage, f"{out.name}:{frame['frame']}")
        if response.stop_reason == "refusal":
            log(f"refusal at {frame['frame']}"); continue
        answer = json.loads(next(b.text for b in response.content if b.type == "text"))
        names = {}
        for row in answer.get("boxes", []):
            k = row.get("n", 0) - 1
            if 0 <= k < len(frame["robots"]):
                names[k] = row
        # Duplicate team claims in one frame are contradictory: keep none of them.
        counts = Counter(r["team"] for r in names.values() if r["team"] in cfg["alliance"])
        result = []
        for k, robot in enumerate(frame["robots"]):
            row = names.get(k, {"team": "unsure", "evidence": "none", "confidence": 0})
            team = row["team"] if counts.get(row["team"], 0) <= 1 else "unsure"
            result.append({"track": robot["track"], "box": robot["box"], "team": team,
                           "evidence": row["evidence"], "confidence": row["confidence"]})
        (folder / f"{frame['frame'][:-4]}.json").write_text(json.dumps(
            {"t": frame["t"], "frame": frame["frame"], "model": model, "cost": cost, "robots": result}, indent=1))
        if time.time() - last > 15 or n == len(todo) - 1:
            log(f"label {n + 1}/{len(todo)} spent ${ledger.data['spent']:.3f} / cap ${cap}"); last = time.time()
    return folder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["local", "label", "solve", "all"],
                   help="local = track + evidence + appearance (free); label = Claude keyframes (paid); "
                        "solve = assignment; all = local + label + solve")
    p.add_argument("--match", type=Path, required=True, help="match config JSON (frames, timing, roster)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, help="detector; default: the match config's weights, else local_robot_v1")
    p.add_argument("--device", default="auto")
    p.add_argument("--appearance", choices=["train", "frozen"],
                   help="train per match (default) or use the frozen ResNet18 encoder")
    p.add_argument("--metric-steps", type=int, help="per-match training steps (default 1200)")
    p.add_argument("--model", default="claude-sonnet-5-5")
    p.add_argument("--effort", default="low")
    p.add_argument("--every", type=float, default=2.0, help="seconds between Claude keyframes")
    p.add_argument("--cap", type=float, default=10.0, help="hard dollar cap on the shared ledger")
    p.add_argument("--ledger", type=Path, default=ROOT / "datasets/consistent_ids_ledger.json")
    p.add_argument("--keyframes", type=Path, help="solve: Claude keyframe folder to use as extra evidence")
    p.add_argument("--use-keyframes", action="store_true", help="solve: use the newest keyframe folder in the run")
    p.add_argument("--execute", action="store_true", help="label: actually make paid calls")
    p.add_argument("--window", type=float, nargs=2, help="label: only keyframes between these video seconds")
    p.add_argument("--tag", default="", help="label: suffix for the keyframe folder name")
    a = p.parse_args()
    if a.metric_steps is not None and (a.metric_steps <= 0 or a.appearance == "frozen"):
        p.error("--metric-steps must be positive and cannot be used with --appearance frozen")
    cfg = load_match(a.match)
    a.weights = a.weights or Path(cfg.get("weights", ROOT / "runs/local_robot_v1/weights/best.pt"))
    a.out.mkdir(parents=True, exist_ok=True)
    tracks = stage_track(cfg, a.out, a.weights, a.device)
    import identity_metric
    fresh = not any((a.out / f).exists() for f in ("evidence.json", "metric_embeddings.npz"))
    crops = identity_metric.allocate_crops(tracks) if fresh else None
    stage_evidence(cfg, a.out, tracks, appearance=crops)
    identity_metric.prepare(cfg, tracks, a.out, a.device, mode=a.appearance, steps=a.metric_steps, crops=crops)
    del crops
    if a.stage == "local":
        return
    if a.stage in ("label", "all"):
        a.keyframes = stage_label(cfg, a.out, tracks, a.model, a.every, a.cap, a.execute, a.ledger, a.effort,
                                  a.window, a.tag)
    if a.stage in ("solve", "all"):
        from identity_solver import solve
        if a.keyframes is None and a.stage == "solve":
            found = sorted(a.out.glob("keyframes_*"))
            a.keyframes = found[-1] if found and a.use_keyframes else None
        solve(cfg, a.out, tracks, a.keyframes)
        if cfg.get("reference"):
            from score_identity import score
            result = score(cfg["reference"], a.out / "predictions")
            (a.out / "score.json").write_text(json.dumps(result, indent=2) + "\n")
            log("score vs " + cfg["reference"] + ": " + json.dumps({k: result[k] for k in
                ("correct", "wrong", "unknown", "missing", "correct_coverage", "name_switches")}))


if __name__ == "__main__":
    main()
