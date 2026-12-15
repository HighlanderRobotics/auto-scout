import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import local_ocr as ocr
import scout_match

WIDTH, HEIGHT, COLS, ROWS = ocr.COMPACT


class LocalOCRTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, AUTO_SCOUT_OCR="auto")
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(ocr._rapid.cache_clear)

    def test_select_backend(self):
        for platform, expected in (("darwin", "vision"), ("win32", "rapid"), ("linux", "rapid")):
            with patch.object(sys, "platform", platform):
                self.assertEqual(ocr.backend(), expected)
        os.environ["AUTO_SCOUT_OCR"] = "vision-single"
        self.assertEqual(ocr.backend(), "vision-single")
        os.environ["AUTO_SCOUT_OCR"] = "oops"
        with self.assertRaises(ValueError):
            ocr.backend()

    def test_cuda_selection_and_model_reuse(self):
        for gpu in (True, False):
            ort, rapid = Mock(), Mock()
            ort.get_available_providers.return_value = ["CUDAExecutionProvider"] if gpu else ["CPUExecutionProvider"]
            engine = rapid.RapidOCR.return_value
            for session in (engine.text_det.infer.session, engine.text_rec.session.session):
                session.get_providers.return_value = ort.get_available_providers.return_value
            with patch.dict(sys.modules, onnxruntime=ort, rapidocr_onnxruntime=rapid):
                ocr._rapid.cache_clear()
                self.assertIs(ocr._rapid(), ocr._rapid())
                rapid.RapidOCR.assert_called_once()
                for key in ("det_use_cuda", "rec_use_cuda"):
                    self.assertEqual(rapid.RapidOCR.call_args.kwargs[key], gpu)
                self.assertEqual(ort.preload_dlls.call_count, int(gpu))

    def test_rapid_overlay_matches_full_frame_parser(self):
        box = [[430, 85], [451, 85], [451, 109], [430, 109]]
        tokens = ocr._tokens([(box, "0", .9)], 400, 0)
        self.assertEqual(scout_match.parse_tokens(tokens)["blue_score"], 0)
        self.assertEqual(ocr._tokens(None, 0, 0), [])
        self.assertEqual(json.loads(json.dumps(tokens))[0]["x"], 840.5)

    def test_reject_boundary_and_outside(self):
        for x, y in ((-10, 35), (WIDTH - 8, 30), (42, HEIGHT - 8),
                     (42, HEIGHT * ROWS + 20), (WIDTH * COLS, 20)):
            self.assertIsNone(ocr._cell(dict(x=x, y=y, w=20, h=20), ocr.COMPACT))

    def test_batches_keep_source_and_skip_padding(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            count = ROWS * COLS
            for i in reversed(range(count + 1)):
                cv2.imwrite(str(path / f"f{i:03}.jpg"), np.full((50, 50, 3), i, np.uint8))

            def fake_read(sheets):
                for f in sorted(sheets.glob("*.jpg")):
                    start = int(f.stem)
                    self.assertEqual(int(cv2.imread(str(f))[30, 40, 0]), start)
                    yield dict(file=f.name, tokens=[
                        dict(x=40, y=30, w=24, h=18, t="FRC 597", c=.9),
                        dict(x=COLS*WIDTH-40, y=ROWS*HEIGHT-30, w=28, h=20, t="702", c=.8),
                        dict(x=WIDTH, y=15, w=52, h=20, t="111", c=.8)])

            with patch.object(ocr, "read_tokens", fake_read):
                reads = ocr._read_grid(sorted(path.glob("*.jpg")), ocr.COMPACT)
            self.assertEqual([(r["file"], r["team"]) for r in reads],
                             [("f000.jpg", "597"), (f"f{count-1:03}.jpg", "702"), (f"f{count:03}.jpg", "597")])

    def test_compact_retry_counts_distinct_crops_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "a.jpg").touch()
            first = dict(file="a.jpg", team="254", confidence=.6)
            detail = dict(first, confidence=.95)
            with patch.object(ocr, "_read_grid", side_effect=[[first] * 3, [detail]]) as grid:
                self.assertEqual(ocr.read_bumpers(path, ["254"]), [detail])
                self.assertEqual([entry.args[1] for entry in grid.call_args_list], [ocr.COMPACT, ocr.DETAIL])

    def test_supported_roster_skips_retry(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "a.jpg").touch()
            hits = [dict(file=str(i), team="254", confidence=.7) for i in range(3)]
            with patch.object(ocr, "_read_grid", return_value=hits) as grid:
                self.assertEqual(ocr.read_bumpers(path, ["254"]), hits)
                grid.assert_called_once()

    def test_empty_input_and_invalid_crop(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(ocr.read_bumpers(Path(d)), [])
            (Path(d) / "bad.jpg").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "bad.jpg"):
                ocr.read_bumpers(Path(d))


if __name__ == "__main__":
    unittest.main()
