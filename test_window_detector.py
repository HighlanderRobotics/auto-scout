import unittest
from unittest.mock import patch

import numpy as np

from window_detector import feature,model_for,peaks,select,training_windows
from test_track_candidates import fixture,observation


class WindowTests(unittest.TestCase):
    def test_chroma_and_motion(self):
        bg = np.zeros((80,100,3),np.uint8)
        frame = bg.copy()
        frame[35:55,20:50,0] = 255
        box = (10,10,60,60)
        blue = feature(frame,bg,box,'blue').reshape(-1,10)
        red = feature(frame,bg,box,'red').reshape(-1,10)
        self.assertGreater(blue[:,0].sum(),0)
        np.testing.assert_allclose(blue[:,0],-red[:,0])
        self.assertGreater(blue[:,5].sum(),0)
        self.assertFalse(feature(frame,frame,box,'blue').reshape(-1,10)[:,5].any())
        self.assertIsNone(feature(frame,bg,(-1,0,20,50),'red'))

    def test_training_excludes_held_match(self):
        cache = {q:(np.full((2,4),q),np.array([0,1])) for q in (1,2,3)}
        with patch('window_detector.train') as train:
            model_for(cache,2)
            self.assertEqual(set(train.call_args.args[0][:,0]),{1,3})

    def test_no_training_from_corner_or_weak(self):
        rows = [dict(observation(50),origin='corner0'),dict(observation(120),origin='local',score=.2)]
        self.assertFalse(list(training_windows(rows,np.random.default_rng(42))))

    def test_shifts_are_separate_and_missing_scores_rejected(self):
        ids = [(0,0,0,0),(0,200,10,0),(0,0,0,10)]
        best = peaks(ids,[.1,.9,.6])
        self.assertEqual(best[0,0],(.6,0,10))
        self.assertEqual(best[0,200],(.9,10,0))
        with self.assertRaises(ValueError):
            peaks(ids,[.4])

    @patch('window_detector.guard_for')
    def test_no_detection_without_current_pixels(self,guard):
        rows = [[observation(50)] for _ in range(5)]
        task = [(2,'2',(120,55),'blue')]
        for best in [{},{(0,200):(.999,0,0)},{(0,0):(.1,0,0)}]:
            self.assertFalse(select(fixture(),rows,task,best,0,.95,1))

    def test_export_measured_box_only(self):
        from window_detector import corroborate
        window = dict(observation(70),guide_team='1',score=.95)
        raw = dict(observation(75),side=None,origin='parallax',score=.09)
        self.assertFalse(corroborate([[]],{0:[window]},{}))
        result = corroborate([[]],{0:[window]},{0:[raw]})
        self.assertEqual(result[0][0]['box'],raw['box'])
        self.assertEqual(result[0][0]['pos'],raw['pos'])
        self.assertIsNone(result[0][0]['detector_side'])
        self.assertEqual(result[0][0]['side'],'blue')
        self.assertFalse(corroborate([[raw]],{0:[window]},{0:[raw]}))

    def test_no_wrong_alliance_or_reused_box(self):
        from window_detector import corroborate
        window = dict(observation(70),guide_team='1',score=.95)
        raw = observation(75)
        self.assertFalse(corroborate([[]],{0:[window]},{0:[dict(raw,side='red')]}))
        self.assertEqual(len(corroborate([[]],{0:[window,window]},{0:[raw]})[0]),1)
