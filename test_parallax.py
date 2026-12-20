import unittest
from evaluate_parallax import proposals
from score_visible_identity import score_frame, references


class ParallaxTests(unittest.TestCase):
    def test_bumper_and_fuel_are_never_robots(self):
        rows = [[0,0,80,80,.9,1],[5,5,81,81,.7,1],[10,60,75,80,.92,3],
                [44,44,50,50,.95,0],[10,10,25,30,.9,2]]
        self.assertEqual([r[2] for r in proposals(rows)], ['blue',None])

    def test_wrong_swapped_and_missing(self):
        ref = {'1':(10,20),'2':(40,20),'3':None,'4':(200,20)}
        result = score_frame(ref,{'2':(10,20),'1':(40,20),'4':(245,20)})
        self.assertEqual((result['visible'],result['wrong'],result['missed']),(3,2,1))

    def test_no_double_credit(self):
        result = score_frame({'1':(10,10),'2':(45,10)}, {'1':(25,10)})
        self.assertEqual((result['correct'],result['missed']),(1,1))

    def test_inconsistent_reference(self):
        row = dict(qm='57',frame='21',team='696',status='visible',x_in='55',y_in='100')
        with self.assertRaises(ValueError):
            references([row,row])
        with self.assertRaises(ValueError):
            references([dict(row,status='hidden')])
