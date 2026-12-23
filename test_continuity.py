import unittest

from continuity import proposal, start_path
from field_calibration import HUB_FACE
from gap_evidence import corroborated, join_opening, path_between
from terrain import L, W


def point(k, x=120, team='1'):
    return dict(t=k/5, x=100*x/L, y=5000/W, source_id=f'{team}:7')


class ContinuityTests(unittest.TestCase):
    def test_anchors_and_occupancy(self):
        points = {0: point(0), 2: point(2, 355), 4: point(4, 128)}
        occupied = {1: [], 2: [], 3: []}
        self.assertIsNone(proposal(points, 0, 4, occupied))
        points[2]['bridged'] = True
        self.assertEqual(len(proposal(points, 0, 4, occupied)), 3)
        occupied[2].append((124, 50))
        self.assertIsNone(proposal(points, 0, 4, occupied))
        self.assertIsNone(path_between((120, 50), (400, 50), 2))
        self.assertIsNone(path_between((120, 50), (120, 50), 26))

    def test_opening_bounds(self):
        p = (HUB_FACE-15, 50)
        self.assertEqual(len(start_path(p, p, 5)), 5)
        self.assertFalse(start_path(p, p, 6))
        self.assertFalse(start_path(p, (400, 50), 4))

    def test_lane_requires_independent_support(self):
        seq = {i: ((120, 50), {}) for i in range(6, 16)}
        anchors = {0: (120, 50), 21: (130, 52)}
        camera = dict(accepted=True, offset=(0, 0))
        hit = [[(306, 15.5, .6)], []]
        rows = [hit if i in (2, 4, 8, 12, 16, 18) else [[], []] for i in range(100)]

        def accepted():
            return corroborated(seq, range(1, 21), anchors, camera, rows, 0)

        self.assertTrue(accepted())
        camera['accepted'] = False
        self.assertFalse(accepted())
        camera['accepted'] = True
        rows[2] = None
        self.assertFalse(accepted())
        rows[:] = [hit]*100
        self.assertFalse(accepted())

    def test_handoff_keeps_raw_and_requires_evidence(self):
        def handoff(votes):
            source = [point(k) for k in range(60, 111)]
            target = [point(k, team='2') for k in range(111, 500)]
            target[30]['source_id'] = '2:8'
            data = dict(fps=5, frames=[dict(t=k/5) for k in range(500)],
                        summary={}, roster=['1', '2'], tracks=[
                            dict(team='1', points=source), dict(team='2', points=target)])
            join_opening(data, votes)
            return data['tracks']

        self.assertEqual(len(handoff({8:'2'})[0]['points']), 51)
        self.assertEqual(len(handoff({8:'2', 9:'2', 7:'1'})[0]['points']), 51)
        left, right = handoff({8:'2', 9:'2'})
        self.assertFalse(left['points'])
        self.assertEqual(len(left['original_points']), 51)
        self.assertEqual(len(right['points']), 440)
        self.assertTrue(right['points'][0]['estimated'])
