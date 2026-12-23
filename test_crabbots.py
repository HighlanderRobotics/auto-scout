import unittest
from score_crabbots import capped, fuse, rescue, select, visible_hits
from unittest.mock import Mock
import numpy as np


def row(x,side=1):
    return dict(score=.8,side=side,box=[x,300,x+60,360],class_id=0)


class DetectorReplayTests(unittest.TestCase):
    def test_bumpers_and_cross_color_duplicates(self):
        guard = Mock()
        guard.reason.return_value = None
        guard.at.return_value = np.diag([.04,.08,1.])
        boxes = [[40,60,100,115,.95,2],[120,50,190,120,.85,0],[121,50,191,120,.8,1]]
        hits = select(boxes,[0,200,1920,720],guard,0,True)
        self.assertEqual(len(hits),1)
        self.assertEqual(hits[0]['box'],[120,250,190,320])

    def test_one_to_one(self):
        self.assertEqual(len(fuse([row(50),row(70)],[row(60)])),2)
        self.assertEqual(visible_hits([(40,25),(43,25)],[row(50)]),1)
        self.assertEqual(visible_hits([(40,25)],[]),0)
        self.assertEqual(len(capped([row(x) for x in range(4)])),3)

    def test_hybrid_avoids_duplicate_and_caps(self):
        self.assertEqual(len(rescue([row(50,None)],[row(55),row(80)])),1)
        self.assertEqual(len(rescue([row(50,None)],[row(155)])),2)
        self.assertEqual(len(rescue([], [row(100*x) for x in range(8)])),6)
