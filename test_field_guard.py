import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from field_guard import FieldGuard, checked_starts, from_config, L, W
from identity_solver import Problem, PARAMS


class FieldTests(unittest.TestCase):
    def setUp(self):
        # One pixel per inch so the expected positions are easy to inspect.
        self.matrix = np.diag([100 / L, 100 / W, 1])
        self.guard = FieldGuard({}, self.matrix, 5, {"4": [140, 120]})
        self.blue = [120, 80, 160, 120]

    def test_opening_is_alliance_specific_and_fades(self):
        self.assertIsNone(self.guard.reason(0, self.blue))
        self.assertIsNone(self.guard.reason(0, [490, 40, 530, 80]))
        self.assertEqual(self.guard.reason(0, [300, 30, 340, 70]), "opening")
        self.assertIsNone(self.guard.reason(3, [300, 30, 340, 70]))
        self.assertLess(self.guard.start_score(0, self.blue, "5", "red"), 0)
        self.assertEqual(self.guard.start_score(8, self.blue, "5", "red"), 0)
        self.assertEqual(self.guard.start_score(0, self.blue, "6", "blue"), 0)

    def test_click_breaks_tie_without_overriding_later_motion(self):
        cfg = dict(teams=["4", "6", "5"], alliance={"4":"blue", "6":"blue", "5":"red"})
        frames = [dict(index=i, t=7+i/5, frame=str(i), robots=[
            dict(track=1, box=self.blue, confidence=.9)]) for i in (0, 10)]
        with patch("field_guard.from_config", return_value=self.guard):
            p = Problem(cfg, {"frames":frames}, np.ones((2, 4)), [], {}, PARAMS)
        self.assertGreater(p.fixed[0,0], p.fixed[0,1])
        self.assertGreater(p.fixed[0,1], p.fixed[0,2])
        self.assertFalse(p.fixed[1].any())
        self.assertLess(self.guard.start_score(0, [120, 205, 160, 245], "4", "blue"), 0)

    def test_rail_margin_and_aspect(self):
        self.assertIsNone(self.guard.reason(22, [-16, 20, 10, 52]))
        self.assertEqual(self.guard.reason(22, [-80, 20, -40, 52]), "outside")
        self.assertEqual(self.guard.reason(22, [120, 20, 145, 120]), "upright")
        self.assertIsNone(self.guard.reason(22, [120, 20, 160, 96]))

    def test_head_size_depends_on_field_location_and_scale(self):
        self.assertEqual(self.guard.reason(42, [103, 185, 119, 202]), "narrow_sideline")
        self.assertIsNone(self.guard.reason(42, [103, 170, 135, 204]))
        self.assertIsNone(self.guard.reason(42, [103, 85, 119, 102]))
        self.assertIsNone(self.guard.reason(42, [303, 185, 319, 202]))

    def test_translation_and_crop_before_tracking(self):
        g = FieldGuard({"translations":[[0, 100, 0]]}, self.matrix, 5)
        class Boxes:
            id = None
            def __len__(self): return 2
            def __getitem__(self, idx): return idx
        boxes = Boxes()
        boxes.xyxy = SimpleNamespace(cpu=lambda:np.array([[200,0,240,40],[0,0,30,40]]))
        result = SimpleNamespace(boxes=boxes)
        g.filter_result(result, 0, (20,80))
        self.assertEqual(result.boxes, [0])
        self.assertEqual(g.rejected["outside"], 1)

    def test_legacy_and_invalid_marks(self):
        self.assertIsNone(from_config({}))
        for marks in ({"8":[10,20]}, {"4":[-1, 45]}, {"4":[float("nan"), 1]}, {"4":True}):
            with self.assertRaises(ValueError):
                checked_starts(marks, ["4"])
        self.assertEqual(checked_starts({"4":[1,2]}, ["4"]), {"4":[1,2]})
