import unittest
from unittest.mock import patch

import numpy as np

from hidden_start import L,W,candidate,propose,recover,supported


class HiddenStartTests(unittest.TestCase):
    def setUp(self):
        self.points = {k:dict(t=k/5,x=(145+15*(k-125))*100/L,y=40*100/W,confidence=.9)
                       for k in range(125,133)}
        self.rows = [[] for _ in range(133)]
        self.motion = np.zeros((133,2))
        self.motion[131,0] = .4

    def test_exit_needs_confirmed_names(self):
        self.assertEqual(candidate(self.points,0),125)
        self.assertIsNone(candidate(self.points,1))
        for p in self.points.values():
            p['estimated'] = True
        self.assertIsNone(candidate(self.points,0))
        self.assertIsNone(candidate({},1))

    def test_crossing_and_cut(self):
        self.assertTrue(supported(self.motion,125))
        self.motion[131,1] = .4
        self.assertFalse(supported(self.motion,125))
        self.motion[131,1] = 0
        self.motion[5,0] = .4
        self.assertFalse(supported(self.motion,125))

    def test_collision_or_sighting_veto(self):
        grid = {'1':self.points}
        self.assertEqual(len(propose(grid,'1',0,self.rows,125)),125)
        grid['2'] = {42:self.points[125]}
        self.assertFalse(propose(grid,'1',0,self.rows,125))
        del grid['2']
        self.rows[22].append(dict(origin='vH2',score=.9,pos=(195,58)))
        self.assertFalse(propose(grid,'1',0,self.rows,125))

    @patch('hidden_start.gates')
    def test_estimates_once_only(self,gates):
        gates.return_value = self.motion
        data = dict(fps=5,frames=[dict(t=k/5) for k in range(133)],roster=list('123456'),
                    summary={'coverage_pass':{}},tracks=[dict(team=t,points=[
                        dict(t=0,x=40,y=60)]) for t in '123456'])
        track = data['tracks'][0]
        track['points'] = list(self.points.values())
        self.assertEqual(recover(data,self.rows,None)['1']['added'],125)
        self.assertFalse(recover(data,self.rows,None))
        self.assertTrue(all(p['estimated'] and p['confidence_level']=='low'
                            for p in track['points'][:125]))
        self.assertEqual(track['points'][125:],list(self.points.values()))
