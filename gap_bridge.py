"""Bridge short gaps in each team's track with lower-confidence detections the tracker dropped.

Robots driving under a TRENCH are partly covered by its roof, so the detector's confidence drops and
ByteTrack (which needs two confident frames in a row to start a track) never confirms them. The map
then joins the last and next sightings with a straight line, often across a BUMP. This step finds,
for every gap of 0.3-4 s between two named sightings of one team, the best chain of raw detections
(confidence >= --min-conf) that links the exit box to the re-entry box at physical speeds, and adds
those boxes to that team with "bridged": true. Boxes that overlap a robot already in the frame, chains
that skip too much, and boxes two teams both want are rejected. Local only; no training or API calls.

  .venv/bin/python gap_bridge.py --match configs/identity_einstein_f1.json --run runs/consistent_ids_einstein_v1
writes RUN/predictions_bridged/ and RUN/gap_bridge.json; score it with score_identity.py.
"""
import argparse
import hashlib
import math
import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2

from consistent_ids import detector_candidates, load_match


PARAMS = {"max_speed_px_s": 900, "margin_px": 160, "max_area_ratio": 2.5, "max_skip": 3, "skip_penalty": 0.05,
         "overlap_iou": 0.3, "color_share": 0.7}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def area(b):
    return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


def plausible(a, b, dt, p):
    """Two boxes of one robot dt seconds apart: bounded speed and size change."""
    (ax, ay), (bx, by) = center(a), center(b)
    if ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 > p["max_speed_px_s"] * dt + p["margin_px"]:
        return False
    ratio = area(a) / area(b)
    return 1 / p["max_area_ratio"] <= ratio <= p["max_area_ratio"]


def detect(model, image_path, crop, imgsz, conf, device):
    x1, y1, x2, y2 = crop
    image = cv2.imread(str(image_path))
    r = model.predict(image[y1:y2, x1:x2], conf=conf, imgsz=imgsz, verbose=False, device=device)[0]
    return detector_candidates(image, crop, r.boxes.data[:, :5].cpu().tolist())


def cached_candidates(tracklets, cfg, weights, min_conf):
    """Reject stale, incompatible or less sensitive detection passes."""
    info = tracklets.get("detector", {})
    if (info.get("crop") != cfg["crop"] or info.get("imgsz") != 960
            or info.get("frames") != str(Path(cfg["frames"]).resolve())
            or min_conf < info.get("conf", 1.0)
            or not weights.is_file()
            or tracklets.get("weights_sha256") != hashlib.sha256(weights.read_bytes()).hexdigest()):
        return {}
    return {frame["frame"]: [c for c in frame["detections"] if c["confidence"] > min_conf]
            for frame in tracklets["frames"] if "detections" in frame}


def color_ok(c, alliance, p):
    """Drop boxes whose bumpers clearly show the other alliance's color."""
    return not (alliance and c["alliance"] and c["alliance"] != alliance and c["share"] >= p["color_share"])


def best_chain(start, end, gap_frames, candidates, fps, p, guard=None):
    """Highest-scoring path start -> (one box per frame, frames may be skipped) -> end.

    start/end: (frame_index, box). candidates: {frame_index: [cand]}. Score is the sum of confidences
    minus skip_penalty per skipped frame; a step may skip at most max_skip frames."""
    nodes = [(start[0], start[1], 0.0, None)]
    for f in gap_frames:
        nodes += [(f, c["box"], c["confidence"], c) for c in candidates.get(f, [])]
    nodes.append((end[0], end[1], 0.0, None))
    # Camera perspective makes a fixed pixel radius far too generous at the
    # back of the field. Use both endpoints, including the final re-entry.
    positions = [guard.floor(f, b) for f,b,_,_ in nodes] if guard else None
    best = [None] * len(nodes)
    best[0] = (0.0, None)
    for j in range(1, len(nodes)):
        fj, bj, cj, _ = nodes[j]
        for i in range(j):
            fi, bi, _, _ = nodes[i]
            if best[i] is None or not 0 < fj - fi <= p["max_skip"] + 1:
                continue
            if not plausible(bi, bj, (fj - fi) / fps, p):
                continue
            penalty = 0.
            if positions is not None:
                a, b = positions[i], positions[j]
                if a is None or b is None:
                    continue
                dt = (fj-fi)/fps
                distance = math.dist(a,b)
                if distance > 210*dt + 23:
                    continue
                # Penalize high-speed excursions and abrupt size changes.
                # A direct skip is cheaper than a detour to a bystander.
                penalty = .55*(distance/(210*dt+10))**2
                penalty += .12*abs(math.log(area(bi)/area(bj)))
                if j < len(nodes)-1 and positions[0] and positions[-1]:
                    frac = (fj-start[0])/(end[0]-start[0])
                    expected = tuple(x+(y-x)*frac for x,y in zip(positions[0],positions[-1]))
                    radius = 20+70*min(fj-start[0],end[0]-fj)/fps
                    penalty += .25*(math.dist(b,expected)/radius)**2
            s = best[i][0] + cj - penalty - p["skip_penalty"] * (fj - fi - 1)
            if best[j] is None or s > best[j][0]:
                best[j] = (s, i)
    if best[-1] is None:
        return None
    chain, k = [], best[-1][1]
    while k:
        chain.append(nodes[k])
        k = best[k][1]
    return list(reversed(chain)), best[-1][0]


def select_bridges(proposals, calibrated):
    """Reject close contests instead of breaking ties by roster order."""
    claims = defaultdict(list)
    for q in proposals:
        for f,c in q["boxes"]:
            claims[f,id(c)].append(q["score"]/len(q["boxes"]))
    contested = set()
    if calibrated:
        for key, scores in claims.items():
            if len(scores)>1:
                first,second = sorted(scores, reverse=True)[:2]
                if first-second < .12:
                    contested.add(key)
    def priority(q):
        return q["score"]/len(q["boxes"]) if calibrated else q["score"]
    claimed, accepted = set(), []
    for q in sorted(proposals, key=priority, reverse=True):
        keys = {(f,id(c)) for f,c in q["boxes"]}
        if keys & (claimed | contested):
            continue
        claimed.update(keys)
        accepted.append(q)
    return accepted


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--predictions-name", default="predictions")
    ap.add_argument("--out-name", default="predictions_bridged")
    ap.add_argument("--weights", type=Path, help="defaults to the detector recorded in RUN/tracklets.json")
    ap.add_argument("--min-conf", type=float, default=0.15)
    ap.add_argument("--min-gap-s", type=float, default=0.3)
    ap.add_argument("--max-gap-s", type=float, default=4.0)
    ap.add_argument("--min-coverage", type=float, default=0.4, help="share of gap frames the chain must fill")
    ap.add_argument("--device", default=None)
    ap.add_argument("--redetect", action="store_true", help="Ignore saved pre-tracker boxes")
    a = ap.parse_args()
    from field_guard import from_config
    cfg = load_match(a.match)
    guard = from_config(cfg)
    p = PARAMS
    alliance_of = {t: side for side in ("red", "blue") for t in cfg.get(side, [])}
    src, dst = a.run / a.predictions_name, a.run / a.out_name
    frames = {int(f.stem[2:]): json.loads(f.read_text()) for f in sorted(src.glob("f_*.json"))}
    tracklets = json.loads((a.run / "tracklets.json").read_text())
    weights = a.weights or Path(tracklets["weights"])
    fps = cfg["fps"]

    # Each team's visible sightings in frame order, and the gaps between them.
    seen = defaultdict(list)
    for f, d in frames.items():
        for r in d["robots"]:
            if r["team"] != "unknown" and r.get("visible", True):
                seen[r["team"]].append((f, r["box"]))
    gaps = []
    for team, s in seen.items():
        for (f0, b0), (f1, b1) in zip(s, s[1:]):
            if a.min_gap_s <= (f1 - f0) / fps <= a.max_gap_s and f1 - f0 > 1:
                gaps.append((team, (f0, b0), (f1, b1)))
    print(f"{len(gaps)} gaps of {a.min_gap_s}-{a.max_gap_s} s across {len(seen)} teams", flush=True)

    cache = {} if a.redetect or a.device or a.weights else cached_candidates(tracklets, cfg, weights, a.min_conf)
    model = None
    raw = {}
    need = sorted({f for _, (f0, _), (f1, _) in gaps for f in range(f0 + 1, f1)})
    for k, f in enumerate(need):
        name = frames[f]["frame"]
        boxes = cache.get(name)
        if boxes is None:
            if model is None:
                from ultralytics import YOLO
                import torch
                model = YOLO(str(weights))
                device = a.device or ("cuda" if torch.cuda.is_available() else
                                      "mps" if torch.backends.mps.is_available() else "cpu")
            boxes = detect(model, Path(cfg["frames"]) / name, cfg["crop"], 960, a.min_conf, device)
        if guard:
            boxes = [c for c in boxes if guard.reason(f, c["box"]) is None]
        taken = [r["box"] for r in frames[f]["robots"]]
        raw[f] = [c for c in boxes if all(iou(c["box"], t) < p["overlap_iou"] for t in taken)]
        if k % 25 == 0:
            print(f"checked {k + 1}/{len(need)} gap frames", flush=True)

    proposals = []
    for team, start, end in gaps:
        gap_frames = list(range(start[0] + 1, end[0]))
        allowed = {f: [c for c in raw.get(f, []) if color_ok(c, alliance_of.get(team), p)] for f in gap_frames}
        found = best_chain(start, end, gap_frames, allowed, fps, p, guard)
        if not found or not found[0]:
            continue
        chain, s = found
        coverage = len(chain) / len(gap_frames)
        if coverage >= a.min_coverage:
            proposals.append({"team": team, "start": start[0], "end": end[0], "score": s, "coverage": coverage,
                              "boxes": [(f, c) for f, _, _, c in chain]})
    accepted = select_bridges(proposals, guard is not None)

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    added = 0
    for q in accepted:
        for f, c in q["boxes"]:
            frames[f]["robots"].append({"team": q["team"], "box": [round(v, 1) for v in c["box"]], "visible": True,
                                        "track": None, "margin": 0.0, "detector_confidence": round(c["confidence"], 4),
                                        "bridged": True})
            added += 1
    for f, d in frames.items():
        (dst / f"f_{f:04d}.json").write_text(json.dumps(d))
    report = {"calibrated_motion": guard is not None, "weights": str(weights), "params": p, "min_conf": a.min_conf, "gaps": len(gaps),
              "proposed": len(proposals), "accepted": len(accepted), "boxes_added": added,
              "bridges": [{"team": q["team"], "from_frame": q["start"], "to_frame": q["end"],
                           "boxes": len(q["boxes"]), "coverage": round(q["coverage"], 2)} for q in accepted]}
    (a.run / "gap_bridge.json").write_text(json.dumps(report, indent=2))
    print(f"bridged {len(accepted)}/{len(gaps)} gaps, added {added} boxes -> {dst}", flush=True)


if __name__ == "__main__":
    main()
