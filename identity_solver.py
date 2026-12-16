"""Global team-identity solver over local tracklets. No API calls.

Inputs (from consistent_ids.py): tracklets.json, evidence.json (local OCR + bumper color),
metric_embeddings.npz (per-match appearance), and optional Claude keyframe labels.

Loop (a few rounds of self-training):
  1. A per-match appearance model (one centroid per team) scores every detection.
  2. Each tracklet is cut where its per-box evidence switches teams for a sustained stretch
     (Viterbi with a switch penalty), so one tracker ID that jumps robots becomes two pieces.
  3. An integer program names every piece at once: a piece gets one team or stays unknown;
     two pieces seen at the same time, or too far apart to be one robot, never share a team;
     bumper color must match the team's alliance; exact bumper reads and Claude names add evidence.
  4. Confidently named pieces re-estimate the team centroids.
Teams never read anywhere start with no centroid; they are found by elimination (the only
same-colored robot left), then learn their own centroid in the next round.
"""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from consistent_ids import log

PARAMS = {
    "ocr_min_conf": 0.5,       # Vision confidence for an exact roster read
    "ocr_bonus": 6.0,          # per distinct exact read, for that team
    "ocr_penalty": 3.0,        # per distinct exact read of another team
    "claude_bonus": 2.0,       # per Claude keyframe name (scaled by its confidence)
    "claude_min_conf": 0.6,
    "color_share": 0.7,        # bumper color counts above this red/blue share
    "color_penalty": 4.0,      # per box with the other alliance's bumper color
    "temperature": 0.07,       # cosine-similarity softmax temperature
    "bg_cos": 0.35,            # similarity of the "not one of these robots" option
    "novel_cos": 0.45,         # similarity given to a team with no centroid yet
    "clip": 4.0,               # per-box evidence clip, so a few boxes cannot dominate
    "switch_cost": 10.0,       # Viterbi penalty for a team change inside a tracklet
    "min_piece": 3,            # shortest piece kept separate after a cut
    "max_internal_gap_s": 0.5, # a tracker that re-finds "its" robot after a longer gap may have jumped objects
    "max_speed_px_s": 900.0,   # faster than this between pieces = different robots
    "speed_margin_px": 160.0,
    "dup_iou": 0.5,            # overlapping boxes this much are one robot, not a conflict
    "rounds": 4,
    "merge_area_ratio": 1.8,   # a box this much larger than its track's recent size likely covers two robots
    "hide_reads": None,        # evaluation only: [start_s, end_s] window whose bumper reads are ignored
}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def center(box):
    return np.array([(box[0] + box[2]) / 2, box[3]])


class Problem:
    def __init__(self, cfg, tracks, features, evidence, keyframes, params):
        self.cfg, self.p = cfg, params
        self.teams = cfg["teams"]
        self.alliance = cfg["alliance"]
        self.det = []  # dicts in embedding order
        for fi, frame in enumerate(tracks["frames"]):
            for ri, robot in enumerate(frame["robots"]):
                self.det.append({"fi": fi, "ri": ri, "t": frame["t"], "track": robot["track"],
                                 "box": robot["box"], "conf": robot["confidence"], "frame": frame["frame"]})
        self.F = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-9)
        key = {(d["fi"], d["ri"]): k for k, d in enumerate(self.det)}
        n, T = len(self.det), len(self.teams)
        # Per-box fixed evidence (independent of the appearance model), shape (n, T).
        self.fixed = np.zeros((n, T))
        self.color = [None] * n
        self.reads = [Counter() for _ in range(n)]
        for row in evidence:
            k = key.get((row["fi"], row["ri"]))
            if k is None:
                continue
            if row["kind"] == "color" and row["alliance"] and row["share"] >= params["color_share"]:
                self.color[k] = row["alliance"]
            elif row["kind"] == "ocr" and row["text"] in self.alliance and row["confidence"] >= params["ocr_min_conf"]:
                hide = params.get("hide_reads")
                if hide and hide[0] <= self.det[k]["t"] <= hide[1]:
                    continue
                self.reads[k][row["text"]] = 1
        from field_guard import from_config
        guard = from_config(cfg)
        self.positions = [guard.floor(tracks["frames"][d["fi"]]["index"], d["box"])
                          if guard else None for d in self.det]
        for k in range(n):
            frame = tracks["frames"][self.det[k]["fi"]]
            for j, team in enumerate(self.teams):
                if guard:
                    self.fixed[k, j] += guard.start_score(frame["index"], self.det[k]["box"],
                                                         team, self.alliance[team])
                if self.color[k] and self.color[k] != self.alliance[team]:
                    self.fixed[k, j] -= params["color_penalty"]
                if self.reads[k]:
                    self.fixed[k, j] += params["ocr_bonus"] if team in self.reads[k] else -params["ocr_penalty"]
        self.claude = 0
        for frame_name, robots in (keyframes or {}).items():
            fi = next((d["fi"] for d in self.det if d["frame"] == frame_name), None)
            for r in robots:
                k = next((kk for kk, d in enumerate(self.det) if d["frame"] == frame_name and
                          iou(d["box"], r["box"]) > .9), None)
                if k is None or r["team"] not in self.alliance or r["confidence"] < params["claude_min_conf"]:
                    continue
                self.fixed[k, self.teams.index(r["team"])] += params["claude_bonus"] * r["confidence"]
                self.claude += 1

    # ------------------------------------------------------------------ appearance
    def gallery_votes(self):
        """Compare different views against independent, readable examples per team."""
        votes = np.zeros_like(self.fixed)
        for j, team in enumerate(self.teams):
            # One anchor per second keeps a single sustained read from dominating.
            anchors = {}
            for k, reads in enumerate(self.reads):
                if (len(reads) != 1 or team not in reads or
                        self.color[k] not in (None, self.alliance[team])):
                    continue
                d = self.det[k]
                sec = int(d["t"])
                if sec not in anchors or d["conf"] > self.det[anchors[sec]]["conf"]:
                    anchors[sec] = k
            if len(anchors) < 3:
                continue
            sim = self.F @ self.F[list(anchors.values())].T
            best = np.partition(sim, -3, axis=1)[:, -3:].mean(axis=1)
            votes[:, j] = np.clip((best - .30) * 10, 0, 3)
        # Only reward the margin over a visually similar teammate.
        return votes - votes.max(axis=1, keepdims=True) * .5

    def box_scores(self, centroids):
        """Per-box log-odds of each team versus 'none of these robots', plus fixed evidence."""
        p = self.p
        sims = np.full((len(self.det), len(self.teams)), p["novel_cos"])
        for j, team in enumerate(self.teams):
            if team in centroids:
                sims[:, j] = self.F @ centroids[team]
        logits = np.concatenate([sims, np.full((len(self.det), 1), p["bg_cos"])], axis=1) / p["temperature"]
        logits -= logits.max(1, keepdims=True)
        logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
        app = np.clip(logp[:, :-1] - logp[:, -1:], -p["clip"], p["clip"])
        return app + self.fixed

    # ------------------------------------------------------------------ pieces
    def unreachable(self, a, b):
        """Allow calibration and box jitter, but split jumps even within one tracker ID."""
        x, y = self.positions[a], self.positions[b]
        if x is None or y is None:
            return False
        dt = abs(self.det[b]["t"] - self.det[a]["t"])
        return math.dist(x, y) > 210 * dt + 23

    def abrupt_turn(self, ks, i):
        """A fast sideways step after smooth travel can be a tracker handoff.

        Split for independent naming. The two halves can still receive the
        same name if this was jitter or an actual high-acceleration maneuver.
        """
        if i < 2:
            return False
        a,b,c = ks[i-2:i+1]
        first, last, now = (self.positions[k] for k in (a,b,c))
        if first is None or last is None or now is None:
            return False
        dt = self.det[c]["t"] - self.det[b]["t"]
        prev = self.det[b]["t"] - self.det[a]["t"]
        if not (0 < dt <= .3 and .75*dt <= prev <= 1.25*dt):
            return False
        expected = tuple(y+(y-x)*dt/prev for x,y in zip(first,last))
        return math.dist(now,last) > 140*dt+8 and math.dist(now,expected) > 130*dt+16

    def pieces(self, scores):
        """Cut each tracklet where the best team changes for a sustained stretch (Viterbi)."""
        by_track = defaultdict(list)
        for k, d in enumerate(self.det):
            by_track[d["track"]].append(k)
        segments = []  # split at gaps: ByteTrack re-association after a loss is the riskiest link
        for track, ks in by_track.items():
            ks.sort(key=lambda k: self.det[k]["t"])
            start = 0
            for i in range(1, len(ks) + 1):
                if (i == len(ks) or self.unreachable(ks[i-1], ks[i]) or self.abrupt_turn(ks,i) or
                        self.det[ks[i]]["t"] - self.det[ks[i - 1]]["t"] > self.p["max_internal_gap_s"]):
                    segments.append((track, ks[start:i])); start = i
        out = []
        for track, ks in segments:
            S = np.concatenate([scores[ks], np.zeros((len(ks), 1))], axis=1)  # last state = unknown
            cost = self.p["switch_cost"]
            best, back = S[0].copy(), []
            for i in range(1, len(ks)):
                stay = best
                move = best.max() - cost
                choose = stay >= move
                back.append(np.where(choose, np.arange(len(best)), best.argmax()))
                best = np.where(choose, stay, move) + S[i]
            state = [int(best.argmax())]
            for b in reversed(back):
                state.append(int(b[state[-1]]))
            state.reverse()
            runs, start = [], 0
            for i in range(1, len(ks) + 1):
                if i == len(ks) or state[i] != state[start]:
                    runs.append(ks[start:i]); start = i
            merged = []  # fold short runs into the previous run; they are noise, not robots
            for r in runs:
                if merged and len(r) < self.p["min_piece"]:
                    merged[-1] = merged[-1] + r
                else:
                    merged.append(r)
            if len(merged) > 1 and len(merged[0]) < self.p["min_piece"]:
                merged[1] = merged[0] + merged[1]; merged.pop(0)
            out.extend({"track": track, "dets": r} for r in merged)
        return out

    def conflicts(self, pieces):
        """Pairs of pieces that cannot be the same robot."""
        p = self.p
        span = []
        for piece in pieces:
            times = {self.det[k]["t"]: k for k in piece["dets"]}
            span.append((min(times), max(times), times))
        pairs = []
        order = sorted(range(len(pieces)), key=lambda i: span[i][0])
        for a_pos, a in enumerate(order):
            a0, a1, at = span[a]
            for b in order[a_pos + 1:]:
                b0, b1, bt = span[b]
                if b0 > a1 + 3.0:
                    break
                common = set(at) & set(bt)
                if common:
                    separate = sum(iou(self.det[at[t]]["box"], self.det[bt[t]]["box"]) < p["dup_iou"] for t in common)
                    if separate >= max(1, len(common) // 2):
                        pairs.append((a, b))
                    continue
                first, second = (a, b) if a1 <= b0 else (b, a)
                f0, f1, ft = span[first]; s0, s1, st = span[second]
                gap = s0 - f1
                if 0 < gap <= 3.0:
                    dist = np.linalg.norm(center(self.det[ft[f1]]["box"]) - center(self.det[st[s0]]["box"]))
                    if (self.unreachable(ft[f1], st[s0]) or
                            dist > p["max_speed_px_s"] * gap + p["speed_margin_px"]):
                        pairs.append((a, b))
        return pairs

    # ------------------------------------------------------------------ assignment
    def assign(self, pieces, scores, conflicts):
        """Integer program: maximize total evidence; one team per piece; no team twice at once."""
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
        P, T = len(pieces), len(self.teams)
        gain = np.array([scores[piece["dets"]].sum(0) for piece in pieces])  # (P, T)
        # Unknown has zero gain and imposes no constraints. Only positive
        # alternatives can improve the objective, so omit the rest entirely.
        active = gain > 0
        if not active.any():
            return [None]*P, [0.0]*P, gain
        variable = np.full((P,T), -1, dtype=int)
        count = int(active.sum())
        variable[active] = np.arange(count)
        rows = list(np.nonzero(active)[0])
        cols = list(range(count))
        row = P
        for a,b in conflicts:
            for j in np.flatnonzero(active[a] & active[b]):
                rows.extend((row,row))
                cols.extend((variable[a,j],variable[b,j]))
                row += 1
        A = coo_matrix((np.ones(len(cols)), (rows,cols)), shape=(row,count)).tocsc()
        result = milp(-gain[active], constraints=LinearConstraint(A, -np.inf, 1),
                      integrality=np.ones(count), bounds=Bounds(0, 1), options={"time_limit": 60})
        if result.x is None:
            raise RuntimeError("identity assignment failed: " + result.message)
        x = np.zeros((P,T), dtype=bool)
        x[active] = result.x > .5
        names = [self.teams[int(row.argmax())] if row.any() else None for row in x]
        # Margin: how much better the chosen team is than its best alternative (or unknown).
        margins = []
        for i, name in enumerate(names):
            if name is None:
                margins.append(0.0); continue
            j = self.teams.index(name)
            others = np.delete(gain[i], j)
            margins.append(float(gain[i, j] - max(0.0, others.max())))
        return names, margins, gain

    def centroids_from(self, pieces, names, margins, min_margin):
        groups = defaultdict(list)
        for piece, name, margin in zip(pieces, names, margins):
            if name and margin >= min_margin:
                groups[name].extend(piece["dets"])
        out = {}
        for team, ks in groups.items():
            v = self.F[ks].mean(0)
            out[team] = v / (np.linalg.norm(v) + 1e-9)
        return out

    def seed_centroids(self):
        """Start from tracklets with repeated exact bumper reads that agree with bumper color."""
        votes = defaultdict(Counter)
        for k, d in enumerate(self.det):
            for team in self.reads[k]:
                votes[d["track"]][team] += 1
        groups = defaultdict(list)
        for track, counter in votes.items():
            (team, count), *rest = counter.most_common() + [(None, 0)]
            if count < 2 or (rest and rest[0][1] >= 2):
                continue
            ks = [k for k, d in enumerate(self.det) if d["track"] == track]
            colors = Counter(self.color[k] for k in ks if self.color[k])
            if colors and colors.most_common(1)[0][0] != self.alliance[team]:
                continue
            # Only boxes near a read: a long tracklet may still jump robots later.
            read_times = [self.det[k]["t"] for k in ks if team in self.reads[k]]
            groups[team].extend(k for k in ks if min(abs(self.det[k]["t"] - t) for t in read_times) <= 2.0)
        out = {}
        for team, ks in groups.items():
            v = self.F[ks].mean(0)
            out[team] = v / (np.linalg.norm(v) + 1e-9)
        return out


def merged_boxes(det, ratio, window_s=2.0):
    """Boxes much larger than the same track's median size nearby (detector merged two robots)."""
    by_track = defaultdict(list)
    for k, d in enumerate(det):
        by_track[d["track"]].append(k)
    out = set()
    for ks in by_track.values():
        area = {k: (det[k]["box"][2] - det[k]["box"][0]) * (det[k]["box"][3] - det[k]["box"][1]) for k in ks}
        for k in ks:
            near = [area[j] for j in ks if abs(det[j]["t"] - det[k]["t"]) <= window_s]
            if len(near) >= 5 and area[k] > ratio * float(np.median(near)):
                out.add(k)
    return out


def load_keyframes(folder):
    if not folder:
        return {}
    out = {}
    for path in sorted(Path(folder).glob("f_*.json")):
        data = json.loads(path.read_text())
        out[data["frame"]] = data["robots"]
    return out


def solve(cfg, out, tracks, keyframes_dir=None, params=None, features_name="metric_embeddings.npz",
          predictions_name="predictions"):
    with np.load(out / features_name) as archive:
        features = archive["features"]
        frozen = "mode" in archive and str(archive["mode"]) == "frozen"
    # Centered frozen features have smaller cosines than the contrastively trained head.
    p = PARAMS.copy()
    if frozen:
        p.update(bg_cos=.08, novel_cos=.15, temperature=.06)
    p.update(params or {})
    evidence = json.loads((out / "evidence.json").read_text())
    problem = Problem(cfg, tracks, features, evidence, load_keyframes(keyframes_dir), p)
    if frozen:
        problem.fixed += problem.gallery_votes()
    centroids = problem.seed_centroids()
    log(f"solve: {len(problem.det)} boxes; seeded teams from bumper reads: {sorted(centroids)}; "
        f"Claude keyframe names used: {problem.claude}")
    history = []
    for rnd in range(p["rounds"]):
        scores = problem.box_scores(centroids)
        pieces = problem.pieces(scores)
        conflicts = problem.conflicts(pieces)
        names, margins, gain = problem.assign(pieces, scores, conflicts)
        named = Counter(n for n in names if n)
        history.append({"round": rnd + 1, "pieces": len(pieces), "conflicts": len(conflicts),
                        "named_pieces": dict(named), "centroid_teams": sorted(centroids)})
        log(f"solve round {rnd + 1}: {len(pieces)} pieces, {len(conflicts)} conflicts, named {dict(named)}")
        if rnd < p["rounds"] - 1:
            centroids = problem.centroids_from(pieces, names, margins, min_margin=5.0)
    # Write predictions in the answer-key format, one file per frame.
    folder = out / predictions_name
    folder.mkdir(exist_ok=True)
    label = {}
    for piece, name, margin in zip(pieces, names, margins):
        for k in piece["dets"]:
            label[k] = (name, margin)
    merged = merged_boxes(problem.det, p["merge_area_ratio"])
    per_frame = defaultdict(list)
    for k, d in enumerate(problem.det):
        name, margin = label[k]
        if k in merged:
            name = None  # one box over two robots: no single name is right
        per_frame[d["fi"]].append({"team": name or "unknown", "box": d["box"], "visible": True,
                                   "track": d["track"], "margin": round(margin, 2),
                                   "detector_confidence": d["conf"]})
    for fi, frame in enumerate(tracks["frames"]):
        robots = per_frame.get(fi, [])
        # Two boxes on one robot (duplicate detections) may share a team; keep the stronger one named.
        seen = {}
        for r in sorted(robots, key=lambda r: -r["detector_confidence"]):
            if r["team"] != "unknown":
                if r["team"] in seen:
                    r["team"] = "unknown"
                else:
                    seen[r["team"]] = True
        (folder / f"{frame['frame'][:-4]}.json").write_text(json.dumps(
            {"time_s": frame["t"], "frame": frame["frame"], "robots": robots}))
    summary = {"params": p, "rounds": history, "merged_boxes_unnamed": len(merged), "seeded_from_bumper_reads": sorted(problem.seed_centroids()),
               "claude_keyframe_names": problem.claude, "keyframes": str(keyframes_dir) if keyframes_dir else None,
               "pieces": [{"track": pc["track"], "start": problem.det[pc["dets"][0]]["t"],
                           "end": problem.det[pc["dets"][-1]]["t"], "boxes": len(pc["dets"]),
                           "team": nm, "margin": round(mg, 2)} for pc, nm, mg in zip(pieces, names, margins)]}
    (out / f"{predictions_name}_summary.json").write_text(json.dumps(summary, indent=1))
    log(f"solve done: predictions in {folder}")
    return folder
