import unittest

from scoreboard_events import align, reconcile


class CreditTests(unittest.TestCase):
    official = dict(foul=5, auto_tower=0, end_tower=0, adjustment=0)

    def analyze(self, gaps, start=48, **overrides):
        rows = [{"time": start+i, "red_gap": n} for i, n in enumerate(gaps)]
        return reconcile(rows, "red", self.official | overrides)

    def test_sustained_award(self):
        result = self.analyze([0]*4+[5]*4)
        self.assertEqual(result["untimed_foul"], 0)
        self.assertEqual(result["events"][0]["clock"], "teleop 1:51")
        self.assertEqual(result["events"][0]["kind"], "likely foul credit")

    def test_dropout_spike_and_clock_freeze(self):
        for gaps, start in [([0]*4+[5, 5, 0, 0], 50), ([0]*4+[5]*3, 157),
                            ([0]*4+[None]*7+[5]*3, 30)]:
            self.assertEqual(self.analyze(gaps, start)["untimed_foul"], 5)

    def test_reversal_and_end_tower(self):
        credit = self.analyze([0]*4+[5]*4+[0]*5, foul=0)
        self.assertEqual([e["kind"] for e in credit["events"]], ["reversed", "correction"])
        credit = self.analyze([0]*4+[10]*4, start=140, foul=0, end_tower=10)
        self.assertEqual(credit["events"][0]["kind"], "possible climb")
        self.assertEqual(self.analyze([0]*5, foul=0, end_tower=10)["events"], [])

    def test_unknown_breakdown_and_conflicts(self):
        rows = [{"time": i, "red_gap": 0 if i < 4 else 5} for i in range(8)]
        self.assertEqual(reconcile(rows, "red", {})["events"][0]["kind"], "unresolved")
        self.assertEqual(self.analyze([0]*4+[5]*5, adjustment=1)["untimed_foul"], 5)
        self.assertEqual(self.analyze([0]*4+[5]*5, foul=10)["untimed_foul"], 10)

    def test_two_sources_and_held_clock(self):
        raw = {"channels": {"blue": [], "red": [{"time": 90, "count": 116}]},
               "observations": [{"time": 90, "red": 116, "redPoints": 1116}]}
        overlay = {"seconds": [{"t": 99, "clock": 73, "red_score": 116},
                               {"t": 170, "clock": 0, "red_score": 200},
                               {"t": 173, "clock": 0, "red_score": 205}]}
        rows = align(raw, overlay, 6)
        self.assertEqual(len(rows), 164)
        self.assertEqual(rows[90]["red_gap"], 0)
        self.assertEqual(rows[90]["red_native_total"], 1116)
        self.assertEqual(rows[163]["red_total"], 205)
        self.assertIsNone(rows[163]["red_gap"])
