import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from app import backend as B
import scout_match


def match(code="qm1", video="abcdefghijk"):
    return dict(event_key="2026cagle", key="2026cagle_" + code,
                videos=[dict(type="youtube", key=video)],
                alliances={s: dict(team_keys=["frc" + t for t in numbers])
                           for s, numbers in [("blue", "123"), ("red", "456")]})


class TournamentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        import lovat_ocr
        self.camera = "configs/camera.json"
        (root / "configs").mkdir()
        (root / self.camera).write_text('{"image_points": []}')
        self.enterContext(patch.multiple(lovat_ocr, BINARY=root / self.camera, TEMPLATE=root / self.camera))
        queue = B.JobQueue.__new__(B.JobQueue)
        queue.paused = set()
        queue.closing = False
        queue.cv, queue.jobs, queue.order = threading.Condition(), {}, []
        self.enterContext(patch.multiple(B, ROOT=root, MATCHES=root / "matches",
                                         LOGS=root / "logs", RUNS=root / "runs", QUEUE=queue))
        self.enterContext(patch.multiple(scout_match, ROOT=root, MATCHES=B.MATCHES))
        self.enterContext(patch.object(B.shutil, "disk_usage", return_value=Mock(free=10 * 1024**3)))
        self.body = dict(event="2026cagle", matches=[match()], naming="frozen",
                         selected=["2026cagle_qm1"], calibration=self.camera)
        self.body["digest"] = B.tournament(self.body)["digest"]

    def test_live_job_without_archive_survives_restart(self):
        self.body["matches"][0]["videos"] = []
        self.body["digest"] = B.tournament(self.body)["digest"]
        folder = B.RUNS / "live"
        folder.mkdir(parents=True)
        clip = folder / ("a" * 32 + ".mp4")
        clip.touch()
        with patch.object(B.LIVE, "start") as start:
            B.start_live(self.body)
            _, _, schedule, add = start.call_args.args
            self.assertTrue(add(schedule[1], clip))
            self.assertFalse(add(schedule[1], clip))
        job = B.QUEUE.jobs[B.QUEUE.order[0]]
        job.status = "failed"
        restored = B.rebuild(job.settings())
        self.assertEqual(restored.meta["source"], str(clip))
        self.assertEqual(restored.row["video"], "")
        with self.assertRaises(ValueError):
            B.validate_clip("../invalid.mp4")

    def test_order_missing_video_and_roster(self):
        missing = match("sf1m1")
        missing["alliances"]["red"]["team_keys"] = []
        rows = B.tournament(dict(self.body, matches=[missing, match("qm10", "bad"), match("qm2")]))["rows"]
        self.assertEqual([r["status"] for r in rows], ["ready", "no video", "incomplete roster"])

    def test_invalid_or_changed_schedule_never_queues(self):
        for changes in [dict(event="../bad"), dict(matches=[match(), match()]),
                        dict(matches=[match("qm9")]), dict(calibration="../private"),
                        dict(matches=[match("../escape")]), dict(naming="bad")]:
            with self.assertRaises(ValueError):
                B.tournament(dict(self.body, **changes), True)
        self.assertFalse(B.QUEUE.jobs)

    def test_queue_once_cancel_and_retry(self):
        first = B.tournament(self.body, True)["first"]
        with self.assertRaises(ValueError):
            B.tournament(self.body, True)
        B.QUEUE.jobs[first].cancel()
        self.assertEqual(B.QUEUE.jobs[first].status, "cancelled")
        B.match_dir("2026cagle_qm1").mkdir(parents=True)
        self.assertEqual(B.tournament(self.body)["rows"][0]["name"], "2026cagle_qm1_retry1")

    def test_report_under_other_name_skipped(self):
        d = B.match_dir("other")
        d.mkdir(parents=True)
        (d / "match.json").write_text(json.dumps(dict(source="https://www.youtube.com/watch?v=abcdefghijk")))
        report = B.RUNS / "other_scout" / "report.html"
        report.parent.mkdir(parents=True)
        report.touch()
        self.assertEqual(B.tournament(self.body)["rows"][0]["status"], "complete")

    def test_low_disk_blocks_download(self):
        job = B.QUEUE.jobs[B.tournament(self.body, True)["first"]]
        with patch.object(B.shutil, "disk_usage", return_value=Mock(free=100)):
            with self.assertRaisesRegex(ValueError, "2 GiB"):
                next(job.iter_steps())

    def prepare(self, blue):
        job = B.QUEUE.jobs[B.tournament(self.body, True)["first"]]
        steps = job.iter_steps()
        self.assertIn("prepare", next(steps)["cmd"])
        d = B.match_dir(job.name)
        (d / "timeline.json").touch()
        (d / "match.json").write_text(json.dumps(dict(
            overlay_teams=dict(blue=blue, red=[]), video="video.mp4", title="QM1",
            frames="frames", fps=5, auto_start=10)))
        return job, steps

    def test_roster_disagreement_stops_before_naming(self):
        _, steps = self.prepare(list("456"))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            next(steps)

    def test_full_scout_pipeline_uses_tba_and_frozen(self):
        job, steps = self.prepare([])
        commands = [s["cmd"] for s in steps]
        self.assertEqual(len(commands), 6)
        self.assertIn("lovat_ocr.py", commands[0])
        self.assertIn("frozen", commands[1])
        self.assertIn("scout_report.py", commands[-1])
        self.assertEqual(job.meta["event"], "2026cagle")
        self.assertEqual(B.read_json(B.match_dir(job.name) / "match_config.json")["blue"], list("123"))

    def test_targeted_search_only_runs_on_map(self):
        self.body["naming"] = "selective"
        job, steps = self.prepare([])
        commands = [s["cmd"] for s in steps]
        self.assertIn("frozen", commands[1])
        self.assertEqual([c[c.index("--selective")+1] for c in commands if "--selective" in c],
                         [job.meta["match_key"]])

    def test_coverage_scout_with_full_detector(self):
        self.body["naming"] = "coverage"
        weights = B.RUNS / "crabbots" / "detector-vH2" / "best.pt"
        weights.parent.mkdir(parents=True)
        weights.touch()
        job, steps = self.prepare([])
        cmds = [s["cmd"] for s in steps]
        self.assertIn("frozen",cmds[1])
        cmd = next(c for c in cmds if "identity_paths.py" in c)
        self.assertIn("--recover-coverage",cmd)
        self.assertIn("--vh2-weights",cmd)
        self.assertEqual(cmd[cmd.index("--selective")+1],job.meta["match_key"])

    def test_pause_restore_and_cancel_pending(self):
        B.tournament(dict(self.body, compact=True), True)
        B.control_event("pause", "2026cagle")
        self.assertIn("2026cagle", B.QUEUE.paused)
        B.QUEUE.jobs.clear()
        B.QUEUE.order.clear()
        B.QUEUE.paused.clear()
        B.restore_pending()
        job, = B.QUEUE.jobs.values()
        self.assertTrue(job.compact)
        self.assertIn("2026cagle", B.QUEUE.paused)
        B.control_event("resume", "2026cagle")
        self.assertFalse(B.QUEUE.paused)
        B.control_event("cancel", "2026cagle")
        self.assertEqual(B.read_json(B.RUNS / "tournament-queue.json"), [])

    def test_retry_failed_uses_fresh_directory(self):
        job = B.QUEUE.jobs[B.tournament(self.body, True)["first"]]
        next(job.iter_steps())
        job.status = "failed"
        B.control_event("restart", "2026cagle")
        self.assertEqual(B.QUEUE.jobs[B.QUEUE.order[-1]].name, job.name + "_retry1")

    def test_cleanup_validates_and_preserves_outputs_and_unrelated_files(self):
        job, steps = self.prepare([])
        job.compact = True
        self.assertIn("--compact", list(steps)[-2]["cmd"])
        d = B.match_dir(job.name)
        meta = B.read_json(d / "match.json")
        (d / "match.json").write_text(json.dumps(dict(meta, source=job.meta["source"])))
        (d / "video.mp4").touch()
        (d / "frames").mkdir()
        (d / "frames/f_0000.jpg").touch()
        (d / "frames/notes.txt").touch()
        ids, mp, rep = [B.RUNS / f"{job.name}_{s}" for s in ("ids", "map", "scout")]
        (ids / "ocr_crops").mkdir(parents=True)
        (ids / "ocr_crops/d00002_05.jpg").touch()
        (ids / "metric_net.pt").touch()
        (ids / "evidence.json").touch()
        with self.assertRaises(ValueError):
            B.clean_tournament(job)
        self.assertTrue((d / "video.mp4").exists())
        mp.mkdir()
        rep.mkdir()
        (mp / "paths.json").write_text('{"tracks":[{"id":"1"}]}')
        (mp / "animation.html").write_text("map")
        (rep / "report.html").write_text("report")
        (rep / "lovat.json").write_text('{"channels":{"red":[1],"blue":[1]}}')
        (rep / "scoreboard.csv").touch()
        (rep / "report.json").write_text(json.dumps(dict(
            robots=[dict(team=t, path=[[23, 1, 1]]) for t in "123456"])))
        B.clean_tournament(job)
        for path in (d / "video.mp4", d / "frames/f_0000.jpg", ids / "ocr_crops/d00002_05.jpg",
                     ids / "metric_net.pt"):
            self.assertFalse(path.exists())
        for path in (d / "frames/notes.txt", ids / "evidence.json", rep / "report.html", mp / "animation.html"):
            self.assertTrue(path.exists())

    def test_lovat_uses_same_match_before_tracking(self):
        import lovat_ocr
        file = B.ROOT / self.camera
        with patch.multiple(lovat_ocr, BINARY=file, TEMPLATE=file):
            self.body["lovat"] = False  # Legacy clients cannot disable full OCR.
            job, steps = self.prepare([])
            cmd = next(steps)["cmd"]
            self.assertIn("lovat_ocr.py", cmd)
            self.assertIn(job.row["video"], cmd)
            self.assertIn("consistent_ids.py", next(steps)["cmd"])


class PressureTests(unittest.TestCase):
    def test_requires_consistent_target_on_opposing_half(self):
        from defense import estimate

        def robot(team, side, x, n=10):
            return dict(team=team, alliance=side, path=[[23 + i/5, x, 50] for i in range(n)])
        pair = [robot("1", "blue", 65), robot("2", "red", 70)]
        self.assertEqual(estimate(pair)["1"]["by_target"], {"2": 2})
        self.assertEqual(estimate(pair)["2"]["seconds"], 0)
        self.assertEqual(estimate(pair + [robot("3", "red", 68)])["1"]["seconds"], 0)
        self.assertEqual(estimate([pair[0], robot("2", "red", 70, 5)])["1"]["seconds"], 0)


class ScoreboardTests(unittest.TestCase):
    def test_total_fuel_and_missing_are_distinct(self):
        from scout_report import scoreboard
        row = match("qm8")
        row["alliances"]["red"]["score"] = 272
        row["score_breakdown"] = {"red": {"hubScore": {"totalCount": 267, "totalPoints": 123}}}
        official = B.event_rows(dict(event="2026cagle", matches=[row]))[0]["official"]
        blue, red = scoreboard(dict(score={"red_final": 263}, official=official,
                                    lovat={"channels": {"red": [{"time": 163, "count": 258}]}}))
        self.assertIsNone(blue["fuel_ocr"])
        self.assertIsNone(blue["total_tba"])
        self.assertEqual([red[k] for k in ("total_ocr", "total_tba", "fuel_ocr", "fuel_tba")],
                         [263, 272, 258, 267])
