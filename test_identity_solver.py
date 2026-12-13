import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import identity_solver as S
from score_identity import score

CFG = {"teams": ["1", "2", "3", "4", "5", "6"], "blue": ["1", "2", "3"], "red": ["4", "5", "6"],
       "alliance": {"1": "blue", "2": "blue", "3": "blue", "4": "red", "5": "red", "6": "red"}}
LOOK = {team: np.eye(8)[i] for i, team in enumerate(CFG["teams"])}


def build(seconds, layout):
    """layout(t) -> list of (track, true team, x). Returns tracks, features, color evidence."""
    frames, feats, evidence = [], [], []
    for fi in range(int(seconds * 5)):
        t = round(fi / 5, 3)
        robots = []
        for ri, (track, team, x) in enumerate(layout(t)):
            robots.append({"track": track, "box": [x, 100, x + 80, 160], "confidence": .9})
            feats.append(LOOK[team] + np.random.RandomState(len(feats)).normal(0, .05, 8))
            evidence.append({"fi": fi, "ri": ri, "kind": "color", "alliance": CFG["alliance"][team], "share": .95})
        frames.append({"index": fi, "t": t, "frame": f"f_{fi:04d}.jpg", "robots": robots})
    return {"frames": frames}, np.array(feats), evidence


def read(evidence, tracks, track, team, every=5):
    for fi, frame in enumerate(tracks["frames"]):
        for ri, robot in enumerate(frame["robots"]):
            if robot["track"] == track and fi % every == 0:
                evidence.append({"fi": fi, "ri": ri, "kind": "ocr", "text": team, "confidence": .95})


def run(tracks, feats, evidence, **params):
    out = Path(tempfile.mkdtemp())
    np.savez(out / "metric_embeddings.npz", features=feats)
    (out / "evidence.json").write_text(json.dumps(evidence))
    folder = S.solve(CFG, out, tracks, None, params=params)
    names = {}
    for path in folder.glob("f_*.json"):
        for r in json.loads(path.read_text())["robots"]:
            names.setdefault(r["track"], set()).add(r["team"])
    return names, folder


class SolverTests(unittest.TestCase):
    def test_unread_third_robot_is_named_by_elimination(self):
        tracks, feats, ev = build(6, lambda t: [(1, "1", 100), (2, "2", 400), (3, "3", 700), (4, "4", 1000)])
        read(ev, tracks, 1, "1"); read(ev, tracks, 2, "2")
        names, _ = run(tracks, feats, ev)
        self.assertEqual(names[3], {"3"})
        self.assertEqual(names[1], {"1"})

    def test_name_carries_to_a_later_unread_tracklet_by_appearance(self):
        # Team 1 is read early on track 1; later it reappears as track 9 with no reads.
        tracks, feats, ev = build(10, lambda t: [(1 if t < 4 else 9, "1", 100), (2, "2", 400), (3, "3", 700)])
        read(ev, tracks, 1, "1"); read(ev, tracks, 2, "2"); read(ev, tracks, 3, "3")
        names, _ = run(tracks, feats, ev)
        self.assertEqual(names[9], {"1"})

    def test_tracklet_that_jumps_robots_is_cut(self):
        # Track 5 follows team 1 for 4 s, then team 2 as the robots pass close by (tracker swap).
        def layout(t):
            return [(5, "1" if t < 4 else "2", 300), (6, "3", 800), (7 if t < 4 else 8, "2" if t < 4 else "1", 360)]
        tracks, feats, ev = build(8, layout)
        read(ev, tracks, 7, "2"); read(ev, tracks, 8, "1"); read(ev, tracks, 6, "3")
        names, folder = run(tracks, feats, ev)
        self.assertEqual(names[5], {"1", "2"})
        early = json.loads((folder / "f_0005.json").read_text())["robots"]
        late = json.loads((folder / "f_0035.json").read_text())["robots"]
        self.assertEqual(next(r["team"] for r in early if r["track"] == 5), "1")
        self.assertEqual(next(r["team"] for r in late if r["track"] == 5), "2")

    def test_wrong_alliance_color_blocks_a_name(self):
        tracks, feats, ev = build(4, lambda t: [(1, "1", 100), (2, "4", 600)])
        read(ev, tracks, 1, "1")
        # Track 2 looks exactly like team 1, but its bumpers are red.
        feats[[k for k, d in enumerate(r for f in tracks["frames"] for r in f["robots"]) if d["track"] == 2]] = LOOK["1"]
        names, _ = run(tracks, feats, ev)
        self.assertNotEqual(names[2], {"1"})

    def test_no_team_twice_in_one_frame(self):
        # Two identical-looking robots at once: they cannot both be team 1.
        def layout(t):
            return [(1, "1", 100), (2, "1", 700)]
        tracks, feats, ev = build(4, layout)
        read(ev, tracks, 1, "1")
        _, folder = run(tracks, feats, ev)
        for path in folder.glob("f_*.json"):
            teams = [r["team"] for r in json.loads(path.read_text())["robots"] if r["team"] != "unknown"]
            self.assertEqual(len(teams), len(set(teams)))


class MapTests(unittest.TestCase):
    def test_named_boxes_become_team_paths_and_unknowns_stay_off_the_map(self):
        from identity_paths import build
        pred = Path(tempfile.mkdtemp())
        for i in range(3):
            (pred / f"f_{i:04d}.json").write_text(json.dumps({"time_s": 5.5 + i / 5, "robots": [
                {"team": "4", "box": [900, 500, 1000, 600], "track": 1},
                {"team": "unknown", "box": [400, 500, 500, 600], "track": 2}]}))
        cfg = dict(CFG, fps=5, teams=CFG["teams"])
        data = build(cfg, pred, Path("configs/einstein_final1_camera_v2.json"), 5.5, 20, "video.mp4")
        self.assertEqual([t["team"] for t in data["tracks"]], ["4"])
        self.assertEqual(len(data["tracks"][0]["points"]), 3)
        self.assertEqual(data["summary"]["unresolved_track_ids"], 1)


class ScoreTests(unittest.TestCase):
    def test_counts(self):
        ref, pred = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        box = lambda x: [x, 0, x + 50, 50]
        (ref / "f_0000.json").write_text(json.dumps({"robots": [
            {"team": "1", "box": box(0), "visible": True}, {"team": "2", "box": box(100), "visible": True},
            {"team": "3", "box": box(200), "visible": True}, {"team": "4", "box": box(300), "visible": True}]}))
        (pred / "f_0000.json").write_text(json.dumps({"robots": [
            {"team": "1", "box": box(2)}, {"team": "3", "box": box(101)}, {"team": "unknown", "box": box(199)}]}))
        r = score(ref, pred)
        self.assertEqual((r["correct"], r["wrong"], r["unknown"], r["missing"]), (1, 1, 1, 1))

class GapBridgeTests(unittest.TestCase):
    P = {"max_speed_px_s": 900, "margin_px": 160, "max_area_ratio": 2.5, "max_skip": 3, "skip_penalty": 0.05,
         "color_share": 0.7}

    def test_chain_follows_robot_and_ignores_far_box(self):
        from gap_bridge import best_chain
        box = lambda x: [x, 500, x + 150, 620]
        cands = {11: [{"box": box(120), "confidence": .4}, {"box": box(1500), "confidence": .9}],
                 12: [{"box": box(220), "confidence": .3}],
                 13: [{"box": box(330), "confidence": .5}]}
        chain, _ = best_chain((10, box(0)), (14, box(440)), [11, 12, 13], cands, 5, self.P)
        self.assertEqual([c[1][0] for c in chain], [120, 220, 330])

    def test_no_chain_when_reentry_is_impossibly_far(self):
        from gap_bridge import best_chain
        box = lambda x: [x, 500, x + 150, 620]
        self.assertIsNone(best_chain((10, box(0)), (11, box(1700)), [], {}, 5, self.P))

    def test_other_alliance_color_rejected(self):
        from gap_bridge import color_ok
        self.assertFalse(color_ok({"alliance": "blue", "share": .9}, "red", self.P))
        self.assertTrue(color_ok({"alliance": "blue", "share": .55}, "red", self.P))
        self.assertTrue(color_ok({"alliance": None, "share": 0}, "red", self.P))


if __name__ == "__main__":
    unittest.main()
