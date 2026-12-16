import sys
import threading
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import live_scout as live
import scout_match
from app import backend as app


class LiveTests(unittest.TestCase):
    def test_links(self):
        for url in ["http://localhost/path", "https://youtube.com.example/watch?v=abcdefghijk",
                    "https://youtube.com@localhost/watch?v=abcdefghijk", "file:///clip.mp4"]:
            with self.assertRaises(ValueError):
                live.watch_url(url)
        self.assertEqual(live.watch_url("https://youtube.com/live/abcdefghijk?si=test"),
                         "https://www.youtube.com/watch?v=abcdefghijk")

    def test_missing_vs_unclear_clock(self):
        blank = [(i, {"title": "Qualification 1 of 74"}, []) for i in range(24)]
        self.assertTrue(scout_match.missing_scoreboard(blank))
        self.assertFalse(scout_match.missing_scoreboard(blank + [(25, {"clock": 0}, [])]))
        self.assertFalse(scout_match.missing_scoreboard(blank + [(25, {"blue_score": 0, "red_score": 0}, [])]))

    def test_countdown_and_roster(self):
        roster = dict(red=["4", "5", "6"], blue=["7", "8", "9"])
        tokens = [dict(x=x, y=95, t=t) for x, team in [(540, "789"), (1240, "456")] for t in team]
        rows = [(i, {"title": "Qualification 11 of 74", "clock": clock}, tokens)
                for i, clock in enumerate([*range(20, 0, -1), 140, 140])]
        self.assertEqual(live.identify(rows, {11: roster}), (11, 0))
        self.assertIsNone(live.identify(rows[:-2], {11: roster}))
        self.assertIsNone(live.identify(rows, {11: dict(roster, blue=["1", "2", "3"])}))
        self.assertIsNone(live.identify(rows, {12: roster}))

    def test_capture_queues_one_closed_clip_and_cleans_segments(self):
        import types
        from unittest.mock import Mock

        def fake_ffmpeg(cmd, cwd, **kwargs):
            lines = []
            for i in range(32):
                name = f"{i:07d}.ts"
                (cwd / name).touch()
                lines.append(f"{name},{6*i},{6*i+6}\n")
            (cwd / "segments.csv").write_text("".join(lines))
            return Mock(returncode=0, poll=lambda: 0)

        def join(cmd, **kwargs):
            Path(cmd[-1]).touch()

        with tempfile.TemporaryDirectory() as tmp, patch.object(live.sys, "platform", "linux"), \
                patch.object(live, "ffmpeg", return_value="ffmpeg"), \
                patch.object(live.subprocess, "Popen", side_effect=fake_ffmpeg), \
                patch.object(live.subprocess, "run", side_effect=join), \
                patch.object(live.shutil, "disk_usage", return_value=types.SimpleNamespace(free=5 * 1024**3)), \
                patch.object(live, "read_overlay", return_value=[]), \
                patch.object(live, "identify", return_value=(38, 7)):
            submit = Mock(return_value=True)
            live.capture("test", Path(tmp), {38: "qm38"}, submit, Mock(), threading.Event())
            submit.assert_called_once()
            self.assertEqual(submit.call_args.args[0], "qm38")
            self.assertEqual(list(Path(tmp).iterdir()), [submit.call_args.args[1]])

    def test_advice(self):
        self.assertIn("recording", app.step_error("Prepare", "ERROR: Sign in to confirm"))
        self.assertIn("roster", app.step_error("Read", "IDENTITY_UNVERIFIED"))
        self.assertIn("Missing scoreboard", app.step_error("Prepare", "Missing scoreboard. Try another feed."))

    def test_unverified_identity_keeps_tracking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "match").mkdir()
            with patch.multiple(app, ROOT=root, MATCHES=root, LOGS=root):
                job = app.Job("match", [
                    ("OCR", [sys.executable, "-c", "raise SystemExit('IDENTITY_UNVERIFIED')", "lovat_ocr.py"]),
                    ("Tracking", [sys.executable, "-c", "print('ok')"])], {})
                job.run()
                self.assertEqual(job.status, "done")
                self.assertEqual([s["status"] for s in job.steps], ["warning", "done"])
                self.assertTrue((root / "match/ocr_warning.json").exists())
                self.assertFalse((root / "match/lovat.json").exists())
