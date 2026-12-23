import unittest
from copy import deepcopy

import numpy as np

from stationary_return import apply, matches, supported, template
from stop_candidates import recover


class StationaryTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(roster=list('123456'), frames=[dict(t=i/5) for i in range(3)],
                         tracks=[dict(team='1', points=[dict(t=.2, x=85, y=20)])])
        self.path = {1: ((100, 50), None, 2)}
        self.box = dict(pos=(100, 50), side='blue', score=.2, box=[0, 0, 30, 30])

    def test_static_background_cannot_confirm_stop(self):
        crop = np.random.default_rng(7).integers(0, 256, (60, 60, 3), dtype=np.uint8)
        self.assertFalse(template([crop], [crop]))
        bands = template([crop], [np.zeros_like(crop)])
        self.assertEqual(matches(bands, crop), 3)

    def test_sparse_support_or_long_gap(self):
        self.assertTrue(supported(dict.fromkeys(range(50), 2), 0, 50))
        self.assertFalse(supported(dict.fromkeys(range(35), 2), 0, 50))
        self.assertFalse(supported(dict.fromkeys(range(50), 1), 0, 50))

    def test_number_veto_and_audit_trail(self):
        old = deepcopy(self.data)
        self.assertFalse(apply(self.data, '1', self.path, {1: {'1': (300, 50)}}))
        self.assertEqual(self.data, old)
        self.assertEqual(apply(self.data, '1', self.path, {})['replaced'], 1)
        self.assertEqual(self.data['tracks'][0]['stop_disputed'], old['tracks'][0]['points'])

    def test_require_adjacent_support_and_distinct_box(self):
        apply(self.data, '1', self.path, {})
        rows = [[], [], []]
        pool = {1: [self.box]}
        self.assertFalse(recover(self.data, rows, pool))
        pool[2] = [self.box]
        self.assertEqual(recover(self.data, rows, pool)[1][0]['guide_team'], '1')
        self.assertEqual(rows, [[], [], []])
        rows[1].append(self.box)
        self.assertFalse(recover(self.data, rows, pool))
