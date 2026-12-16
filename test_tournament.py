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
        self.camera = "configs/camera.json"
        (root / "configs").mkdir()
        (root / self.camera).write_text('{"image_points": []}')
        queue = B.JobQueue.__new__(B.JobQueue)
        queue.cv, queue.jobs, queue.order = threading.Condition(), {}, []
        self.enterContext(patch.multiple(B, ROOT=root, MATCHES=root / "matches",
                                         LOGS=root / "logs", RUNS=root / "runs", QUEUE=queue))
        self.enterContext(patch.multiple(scout_match, ROOT=root, MATCHES=B.MATCHES))
        self.enterContext(patch.object(B.shutil, "disk_usage", return_value=Mock(free=10 * 1024**3)))
        self.body = dict(event="2026cagle", matches=[match()], naming="frozen",
                         selected=["2026cagle_qm1"], calibration=self.camera)
        self.body["digest"] = B.tournament(self.body)["digest"]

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
        d.mkdir(parents=True)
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
        self.assertEqual(len(commands), 5)
        self.assertIn("frozen", commands[0])
        self.assertIn("scout_report.py", commands[-1])
        self.assertEqual(job.meta["event"], "2026cagle")
        self.assertEqual(B.read_json(B.match_dir(job.name) / "match_config.json")["blue"], list("123"))
