import unittest

import numpy as np

from field_fusion import Point, project, combine, fragments, identify, recover


def sample(x, name=None, color='blue'):
    return Point(np.array([float(x), 50.]), color, .8, 'front', (name,) if name else ())


class TestFusion(unittest.TestCase):
    def test_projection(self):
        np.testing.assert_allclose(project([0, 0, 20, 30], np.eye(3)), [10, 28.3])
        self.assertIsNone(project([0, 0, 20, 30], np.zeros((3, 3))))
        self.assertIsNone(project([700, 0, 720, 30], np.eye(3)))

    def test_one_to_one(self):
        result = combine([sample(5), sample(20)], [sample(7), sample(21, color='red'), sample(80)])
        self.assertEqual(len(result), 4)
        self.assertEqual(result[0].sources, 'both')
        self.assertAlmostEqual(result[0].xy[0], 6)

    def test_holdout_and_gap(self):
        tracks = fragments([[sample(0, '123')], [], [sample(10)]])
        self.assertFalse(identify(tracks, hidden=0))
        named = identify(tracks)
        self.assertNotIn((1, '123'), named)
        xy, source = recover(named, 1, '123', 1)
        self.assertEqual(source, 'interpolation')
        self.assertEqual(xy[0], 5)

    def test_conflict_and_expiration(self):
        self.assertEqual(identify(fragments([combine([sample(1, '123')], [sample(2, '456')])])), {})
        tracks = fragments([[sample(0, '123')]] + [[sample(0)]] * 12)
        self.assertNotIn((11, '123'), identify(tracks))
