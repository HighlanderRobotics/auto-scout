import unittest

import scout_match as S
import scout_report as R
from field_calibration import L, LANDMARKS, fit


def tok(t, x, y, h=20):
    return {"t": t, "x": x, "y": y, "h": h, "w": 40, "c": 1}


class OverlayTests(unittest.TestCase):
    def test_parse_championship_overlay(self):
        tokens = [tok("CHAMPIONSHIP", 539, 39, 18), tok("FIRST 2026", 540, 22, 12), tok("Einstein Final 1", 960, 39, 17),
                  tok("NEWTON", 614, 100, 37), tok("164", 838, 100, 45), tok("2:11", 961, 99, 42), tok("111", 1080, 100, 45),
                  tok("868", 522, 148), tok("2910", 631, 148), tok("2046", 741, 148),
                  tok("4065", 1209, 148), tok("GAio 4414", 1303, 147, 25), tok("1323", 1431, 148), tok("REBUILT A0S", 1381, 37, 32)]
        p = S.parse_tokens(tokens)
        self.assertEqual((p["clock"], p["blue_score"], p["red_score"]), (131, 164, 111))
        self.assertEqual(p["blue"], ["868", "2910", "2046"])
        self.assertEqual(p["red"], ["4065", "4414", "1323"])
        self.assertEqual(p["title"], "Einstein Final 1")

    def test_team_read_twice_counts_once(self):
        # RapidOCR on NorCal QM3 also reads a small "7137" mark beside the team name.
        tokens = [tok("3970", 522, 98, 22), tok("2204", 632, 98, 24), tok("7137", 695, 96, 17), tok("7137", 742, 98, 23),
                  tok("9470", 1213, 98, 25), tok("5104", 1322, 98, 26), tok("10339", 1432, 98, 22)]
        p = S.parse_tokens(tokens)
        self.assertEqual(p["blue"], ["3970", "2204", "7137"])
        self.assertEqual(p["red"], ["9470", "5104", "10339"])

    def test_auto_start_is_one_second_before_0_19(self):
        clocks = [20, 20, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11]
        rows = [(t * 1.0, {"clock": c}, []) for t, c in enumerate(clocks)]
        self.assertEqual(S.find_auto_start(rows), 2.0)

    def test_no_auto_start_without_countdown(self):
        rows = [(t * 1.0, {"clock": 20}, []) for t in range(10)]
        self.assertIsNone(S.find_auto_start(rows))


class ReportTests(unittest.TestCase):
    def test_lovat_left_right_per_alliance(self):
        self.assertEqual(R.lovat_position("far_trench", "blue"), "LEFT_TRENCH")
        self.assertEqual(R.lovat_position("far_trench", "red"), "RIGHT_TRENCH")
        self.assertEqual(R.lovat_position("near_bump", "red"), "LEFT_BUMP")

    def test_crossing_through_near_trench(self):
        pts = [{"t": 1.0, "x": 140.0, "y": 290.0}, {"t": 1.2, "x": 200.0, "y": 292.0}]
        c = R.crossings(pts, "blue")
        self.assertEqual(len(c), 1)
        self.assertEqual((c[0]["lane"], c[0]["position"], c[0]["direction"], c[0]["seen"]), ("near_trench", "RIGHT_TRENCH", "out", True))
        red = R.crossings([{"t": 1.0, "x": L - 140, "y": 290.0}, {"t": 3.0, "x": L - 200, "y": 292.0}], "red")
        self.assertEqual((red[0]["position"], red[0]["seen"]), ("LEFT_TRENCH", False))


class CalibrationTests(unittest.TestCase):
    def test_fit_recovers_exact_points(self):
        import numpy as np
        H = np.array([[1.6, 0.2, 300], [0.0, 1.1, 250], [0.0, 0.0004, 1.0]])
        pts = {}
        for k, _, (x, y), _ in LANDMARKS[:7]:
            q = H @ np.array([x, y, 1.0])
            pts[k] = [q[0] / q[2], q[1] / q[2]]
        _, res = fit(pts)
        self.assertLess(max(res.values()), 0.5)

    def test_needs_four_points(self):
        with self.assertRaises(ValueError):
            fit({LANDMARKS[0][0]: [1, 2], LANDMARKS[1][0]: [3, 4], LANDMARKS[2][0]: [5, 9]})


if __name__ == "__main__":
    unittest.main()
