import unittest
from unittest.mock import patch

from guided_detection import missing
from score_guided import recover


class GuidedTests(unittest.TestCase):
    def setUp(self):
        self.query=dict(k=0,team='1',side='blue',pos=[120,100],left=100,top=100)
        self.box=[40,30,110,110,.85,1]

    def count(self, boxes, existing=()):
        with patch('score_guided.queries',return_value=[self.query]), patch('score_guided.guard_for') as guard:
            guard.return_value.reason.return_value=None
            guard.return_value.floor.return_value=(120,115)
            out=recover({},[list(existing)],[dict(query=self.query,boxes=boxes)])
        return len(out[0])-len(existing)

    def test_actual_box_required(self):
        self.assertEqual(self.count([]),0)
        self.assertEqual(self.count([self.box,self.box]),1)
        for bad in (self.box[:5]+[2],self.box[:5]+[0],[0]+self.box[1:],self.box[:4]+[.2,1]):
            self.assertEqual(self.count([bad]),0)

    def test_reject_duplicate_from_any_view(self):
        for origin in ('corner0','local'):
            r=dict(pos=(128,107),side='blue',origin=origin,box=[140,130,210,210])
            self.assertEqual(self.count([self.box],[r]),0)

    def test_never_guess_unaccounted_box(self):
        with patch('guided_detection.samples',return_value={'1':{0:dict(x=10,y=10)},
                                                            '2':{0:dict(x=40,y=50)}}):
            d=dict(roster=['1','2'])
            self.assertEqual(len(list(missing(d,[[]]))),2)
            self.assertFalse(list(missing(d,[[dict(pos=(580,200),side='blue')]])))

    def test_cross_scale_needs_overlapping_same_color(self):
        from score_guided import cross_scale
        crop=[[40,30,110,110,.16,1]]
        full=[[140,130,210,210,.25,1]]
        self.assertEqual(len(list(cross_scale(self.query,crop,full,[0,0]))),1)
        self.assertFalse(list(cross_scale(self.query,crop,full,[90,0])))
        full[0][-1]=0
        self.assertFalse(list(cross_scale(self.query,crop,full,[0,0])))
