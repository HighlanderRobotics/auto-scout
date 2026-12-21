from copy import deepcopy
import unittest

from corner_audit import assess
from separate_tracks import adjust
from velocity_bridge import curve, refine
from terrain import L,W,inches


def point(x,y=55):
    return dict(x=x*100/L,y=y*100/W)


class VelocityTests(unittest.TestCase):
    def test_constant_speed(self):
        pts = {k:point(50+10*k) for k in range(10)}
        route = curve(pts,2,7)
        self.assertEqual(len(route),4)
        for k,p in route.items():
            self.assertAlmostEqual(p[0],50+10*k)

    def test_bend_and_missing_shoulder(self):
        pts = {0:point(50,65),1:point(60),4:point(90),5:point(100,65)}
        self.assertLess(curve(pts,1,4)[2][1],55)
        pts[0]['bridged'] = True
        self.assertEqual(curve(pts,1,4),{})

    def test_blocked_and_fast(self):
        self.assertFalse(curve({k:point(110+k*30,150) for k in range(6)},1,4))
        self.assertFalse(curve({k:point(35+k*50) for k in range(6)},1,4))

    def test_no_adjustment_of_detector_points(self):
        pts = [dict(point(50+10*k,65 if k in (0,5) else 55),t=k/5) for k in range(6)]
        for k in (2,3):
            pts[k].update(estimated=True,method='terrain_recovery')
        data = dict(fps=5,frames=[dict(t=k/5) for k in range(6)],
                    tracks=[dict(team='1',points=pts)])
        original = deepcopy(pts)
        self.assertEqual(refine(data),2)
        for k in (0,1,4,5):
            self.assertEqual(pts[k],original[k])
        self.assertEqual(refine(data),0)

    def test_disallow_clipping_an_obstacle(self):
        self.assertIsNone(adjust((182,160),(130,160),(230,160),[(182,162)]))

    def test_reference_counts_missing_robots(self):
        data = dict(frames=[dict(t=0)],tracks=[dict(team='1',points=[dict(point(100),t=0)])])
        result = assess(data,{(0,'2'):(100,55),(0,'3'):(150,55)})
        self.assertEqual((result['wrong'],result['missed']),(1,1))

    def test_encounters_and_large_changes(self):
        from velocity_bridge import isolated
        grid = {'2':{1:point(90)}}
        self.assertFalse(isolated(grid,'1',{1:(51,55)},{1:(45,55)}))
        self.assertFalse(isolated(grid,'1',{1:(20,55)},{1:(41,55)}))
        self.assertTrue(isolated(grid,'1',{1:(40,55)},{1:(41,55)}))

    def test_corner_vote_requires_unambiguous_neighbor(self):
        from corner_relabel import merge
        data = dict(frames=[dict(t=0)],roster=['1','2','3','4','5','6'],
                    tracks=[dict(team=str(i),points=[dict(point(x),t=0)])
                            for i,x in [(1,60),(2,100)]])
        self.assertEqual(merge(data,{},{(0,'2'):(80,55)}),{})
        self.assertEqual(merge(data,{},{(0,'4'):(60,55)}),{})
        self.assertEqual(merge(data,{},{(0,'2'):(60,55)})[0,'1'][0],'2')
        prior = {(0,'1'):('1',None)}
        self.assertEqual(merge(data,prior,{(0,'2'):(60,55)}),prior)

    def test_corner_needs_repetition_and_fewer_jumps(self):
        from parallax_relabel import relabel
        def example():
            roster = list('123456')
            return dict(frames=[dict(t=k/5) for k in range(10)],fps=5,summary={},
                        roster=roster,tracks=[dict(team=t,points=[
                            dict(point(50+80*(i^int(i<2 and 2<=k<8))),t=k/5)
                            for k in range(10)]) for i,t in enumerate(roster)])
        for count in (3,6):
            data = example()
            relabel(data,{(k,'1'):('2',None) for k in range(2,2+count)},corner=True)
            self.assertEqual(bool(data['summary']['corner_relabel']),count==6)
