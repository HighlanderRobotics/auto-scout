from collections import defaultdict
from copy import deepcopy
import unittest

import numpy as np

from event_gallery import add_gallery,repair,similarities,winners
from terrain import L,W


class EventGalleryTest(unittest.TestCase):
    def test_only_exact_number_and_one_reference_per_second(self):
        bank = defaultdict(dict)
        items = [(k,0,[],'blue',dict(p=.999,team='1',read=read),np.ones(2))
                 for k,read in [(0,'1'),(1,'1'),(5,'2'),(10,'1')]]
        add_gallery(bank,1,list('123456'),items)
        self.assertEqual(list(bank['1']),[(1,0),(1,2)])

    def test_match_exclusion_before_rank(self):
        a,b = np.eye(2)
        bank = {'1':{(7,0):a,(7,1):a,(8,0):b,(8,1):b},'2':{(9,0):a,(9,1):a}}
        teams,scores = similarities(7,bank,np.array([a]))
        np.testing.assert_allclose(scores,[[0,1]])
        self.assertEqual(list(winners(teams,scores)),['2'])
        self.assertEqual(list(winners(teams,np.array([[.75,.7],[.56,.21]]))),[None,None])

    def example(self):
        def track(team,xs,source):
            return dict(team=team,points=[dict(t=k/5,x=100*x/L,y=100*55/W,source_id=s)
                                          for k,(x,s) in enumerate(zip(xs,source))])
        tracks = [track('1',[90,160,160,160,160,90],['2:1']+['tmp']*5),
                  track('2',[160,90,90,90,90,160],['tmp']+['2:1']*4+['tmp'])]
        data = dict(roster=list('123456'),frames=[dict(t=k/5) for k in range(6)],
                    tracks=tracks,summary={})
        return data,{k:{'1':(90,55)} for k in range(1,6)}

    def test_swap_preserves_positions_and_marks_inferred_team(self):
        data,refs = self.example()
        original = deepcopy(data)
        self.assertEqual(repair(data,refs),[(1,4,'1','2')])
        self.assertTrue(data['tracks'][1]['points'][2]['by_exclusion'])
        for k in range(6):
            self.assertEqual(sorted(t['points'][k]['x'] for t in data['tracks']),
                             sorted(t['points'][k]['x'] for t in original['tracks']))
        self.assertFalse(repair(data,refs))

    def test_must_rejoin_and_avoid_contradictions(self):
        for change in ('missing','conflict','short','unlinked'):
            data,refs = self.example()
            if change=='missing':
                del refs[5]
            elif change=='conflict':
                refs[2] = {'2':(90,55)}
            elif change=='short':
                del refs[2],refs[3]
            else:
                data['tracks'][0]['points'][0]['source_id'] = 'other'
            self.assertFalse(repair(data,refs))
