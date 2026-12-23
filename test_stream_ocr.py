import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch, Mock

import cv2
import numpy as np

from app import backend
import consistent_ids as ids
import gap_bridge
import identity_metric as metric
import local_ocr
import lovat_ocr


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_ordered_shared_crops_match_separate_decode(self):
        rng = np.random.default_rng(11)
        frames = []
        for i in range(4):
            f = f"f_{i:04}.jpg"
            cv2.imwrite(str(self.root / f), rng.integers(0, 256, (90, 140, 3), dtype=np.uint8))
            frames.append(dict(frame=f, robots=[dict(box=[5, 4, 98, 80])] if i != 2 else []))
        cfg = dict(frames=self.root, teams=["100"])
        tracks = dict(frames=frames)
        crops = metric.allocate_crops(tracks)
        with patch.object(local_ocr, "backend", return_value="rapid"), patch.object(
                local_ocr, "read_tokens", return_value=[]):
            evidence = ids.stage_evidence(cfg, self.root, tracks, appearance=crops)
        self.assertEqual([r["fi"] for r in evidence], [0, 1, 3])
        self.assertFalse((self.root / "ocr_crops").exists())
        np.testing.assert_array_equal(crops, metric.load_crops(cfg, tracks))
        self.assertIsNone(metric.allocate_crops({"frames": [{"robots": [None]*7000}]}))

    def test_buffered_jpegs_can_be_read_again_after_spill(self):
        with tempfile.SpooledTemporaryFile(max_size=64) as spool:
            files = []
            for i in (40, 85):
                ok, encoded = cv2.imencode(".jpg", np.full((40, 50, 3), i, np.uint8))
                self.assertTrue(ok)
                files.append(local_ocr.BufferedCrop(spool, str(i), encoded))
            for f in files + files:
                self.assertEqual(f.decode().mean(), int(f.name))

    def test_cached_candidates_reject_changed_settings(self):
        weights = self.root / "weights"
        weights.write_bytes(b"one")
        cfg = dict(frames=str(self.root), crop=[0, 0, 50, 50])
        tr = dict(detector=dict(cfg, imgsz=960, conf=.1), weights_sha256=hashlib.sha256(b"one").hexdigest(),
                  frames=[dict(frame="f", detections=[dict(confidence=.11), dict(confidence=.2)])])
        cached = gap_bridge.cached_candidates
        self.assertEqual(cached(tr, cfg, weights, .15), {"f": [dict(confidence=.2)]})
        self.assertFalse(cached(tr, cfg, weights, .05))
        self.assertFalse(cached(tr, dict(cfg, crop=[]), weights, .15))
        self.assertFalse(cached({}, cfg, weights, .15))
        weights.write_bytes(b"two")
        self.assertFalse(cached(tr, cfg, weights, .15))

    def test_augmentation_matches_pixel_math(self):
        image = np.random.default_rng(91).integers(0, 256, (140, 176, 3), dtype=np.uint8)
        for seed in range(32):
            rng = random.Random(seed)
            y, x = rng.randint(0, 12), rng.randint(0, 16)
            crop = image[y:y+128, x:x+160]
            if rng.random() < .5:
                crop = crop[:, ::-1]
            if rng.random() < .8:
                crop = np.clip(crop.astype(np.float32)*rng.uniform(.75, 1.25)
                               + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
            np.testing.assert_array_equal(metric.augment(image, random.Random(seed)), crop)

    def test_scoreboard_reuse_and_invalidation(self):
        source = self.root / "video.mp4"
        source.write_bytes(b"test")
        stream = self.root / "lovat_input.mp4"
        stream.write_bytes(b"stream")
        (self.root / "lovat_input.json").write_text(json.dumps(dict(lovat_ocr._stamp(source), stream_bytes=6)))
        self.assertEqual(lovat_ocr.prepared_input(self.root), stream)
        source.write_bytes(b"different")
        self.assertIsNone(lovat_ocr.prepared_input(self.root))

    def test_fallback_to_original_for_incomplete_scores(self):
        (self.root / "match.json").write_text('{"title":"Qualification 1"}')
        with patch.object(lovat_ocr, "prepared_input", return_value=self.root/"lovat_input.mp4"), \
                patch.object(lovat_ocr, "extract", return_value={"observations":[]}), \
                patch.object(lovat_ocr, "extract_original", return_value={"channels":{}}) as fallback:
            lovat_ocr.run(self.root, "demo", "id", [])
        fallback.assert_called_once()
        self.assertEqual(json.loads((self.root / "lovat.json").read_text())["inputMode"], "original")

    def test_mac_sleep_guard_only_during_tournament(self):
        worker = Mock(pid=45)
        worker.wait.return_value = 0
        with patch.object(backend.sys, "platform", "darwin"), patch.object(backend.subprocess, "Popen") as popen:
            backend.wait_for_step(worker, None, None)
            popen.assert_not_called()
            popen.return_value.poll.return_value = None
            self.assertEqual(backend.wait_for_step(worker, "2026cagle", None), 0)
            self.assertEqual(popen.call_args.args[0], ["/usr/bin/caffeinate", "-i", "-w", "45"])
            popen.return_value.terminate.assert_called_once()

    def test_camera_translation_and_projection(self):
        import camera_shift
        ref = np.random.default_rng(15).integers(0, 256, (600, 900), dtype=np.uint8)
        points = [[160, 195], [375, 250], [540, 315], [720, 350]]
        image = np.roll(ref, (50, 4), (0, 1))
        np.testing.assert_equal(camera_shift.offset(ref, image, points), [4, 50])
        self.assertIsNone(camera_shift.offset(ref, np.zeros_like(image), points))
        cal = {"translations": [[0, 0, 0], [25, 10, 50]]}
        m = camera_shift.frame_matrix(cal, np.eye(3), 10)
        np.testing.assert_allclose(m @ [25, 50, 1], [21, 30, 1])

    def test_unrelated_camera_needs_review(self):
        import camera_shift
        ref = np.random.default_rng(0).integers(0, 256, (600, 900), dtype=np.uint8)
        (self.root / "frames").mkdir()
        cv2.imwrite(str(self.root / "frames/f_0000.jpg"), ref)
        source = self.root / "calibration.json"
        source.write_text(json.dumps(dict(image_points=[[160,195],[375,250],[540,315],[720,350]])))
        target = self.root / "new"
        (target / "frames").mkdir(parents=True)
        cv2.imwrite(str(target / "frames/f_0000.jpg"), np.zeros_like(ref))
        with self.assertRaisesRegex(ValueError, "uncertain"):
            camera_shift.align(source, target)
