import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import scout_match as scout


URL = "https://www.youtube.com/watch?v=abcdefghijk"


def process(message, status):
    proc = MagicMock(stdout=[message], returncode=status)
    proc.__enter__.return_value = proc
    return proc


class RecoveryTests(unittest.TestCase):
    def test_staged_video(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(scout, "ROOT", Path(tmp)), \
                patch.object(scout, "ffprobe_duration", return_value=215), \
                patch("subprocess.Popen") as popen:
            staged = Path(tmp, "runs/event-downloads/abcdefghijk.mp4")
            staged.parent.mkdir(parents=True)
            staged.write_bytes(b"match")
            target = Path(tmp, "video.mp4")
            scout.download(URL, target)
            self.assertEqual(target.read_bytes(), b"match")
            self.assertFalse(staged.exists())
            popen.assert_not_called()

    @patch("scout_match.ffmpeg", return_value="ffmpeg")
    @patch("time.sleep")
    @patch("subprocess.Popen")
    def test_refresh(self, popen, sleep, ffmpeg):
        popen.side_effect = [process("HTTP Error 403", 1), process("done", 0)]
        scout.download("https://example.org/video", Path("video.mp4"))
        self.assertEqual(popen.call_count, 2)
        sleep.assert_called_once_with(20)

    @patch("scout_match.ffmpeg", return_value="ffmpeg")
    @patch("time.sleep")
    @patch("subprocess.Popen")
    def test_bounded_failures(self, popen, sleep, ffmpeg):
        for message, count in [("HTTP Error 403 Sign in", 1), ("timed out", 2)]:
            popen.reset_mock()
            popen.return_value = process(message, 1)
            with self.assertRaises(subprocess.CalledProcessError):
                scout.download("https://example.org/video", Path("video.mp4"))
            self.assertEqual(popen.call_count, count)
