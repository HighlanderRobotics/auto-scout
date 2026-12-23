import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from app import backend as app
from fuel_tracks import TOP, candidates, track, publish


class FlightTests(unittest.TestCase):
    def test_mask(self):
        im = np.zeros((250,600,3),np.uint8)
        cv2.circle(im,(80,120),8,(0,235,255),-1)
        cv2.circle(im,(140,120),8,(255,0,0),-1)
        cv2.rectangle(im,(320,60),(460,95),(0,235,255),-1)
        pts = candidates(im)
        self.assertEqual(len(pts),1)
        self.assertEqual(pts[0][:2],(80.5,120.5+TOP))

    def test_two_arcs_cross_and_drop(self):
        frames = []
        for i in range(27):
            y = 225+.5*(i-12)**2
            points = [(300+10*i,y,120),(560-10*i,y,120)]
            if i in (12,13):
                points.pop(0)
            frames.append(points+[(400,260,120)])
        n,flights = track(frames,dict(blue=(315,310,55),red=(545,310,55)),405)
        self.assertEqual(n,27)
        self.assertCountEqual([f['side'] for f in flights],['blue','red'])
        for f in flights:
            self.assertGreater(f['approach'],12)
            vx = np.diff([x for _,x,y in f['points']])
            self.assertTrue(all(vx>0) or all(vx<0))
        self.assertEqual(sum(len(f['points']) for f in flights),52)

    def test_straight_movement_and_static(self):
        stream = [[(80+i,250+6*i,100),(300,290,130)] for i in range(30)]
        self.assertEqual(track(stream,{},400)[1],[])

    def test_replay_job(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            match = root/'matches'/'q1'
            match.mkdir(parents=True)
            out = root/'runs'/'q1_balls'
            with patch.multiple(app,ROOT=root,RUNS=root/'runs',MATCHES=root/'matches'):
                with self.assertRaises(ValueError):
                    app.plan_fuel("q1")
                (match/'video.mp4').touch()
                (match/'calibration.json').write_text('{}')
                (match/'match.json').write_text(json.dumps(dict(title='</script>',auto_start=0)))
                self.assertEqual(app.plan_fuel("q1").meta['fuel'],'q1_balls')
                publish(dict(flights=[]),match,out)
                self.assertEqual(json.loads((out/'flights.json').read_text())['video'],'../../matches/q1/video.mp4')
                self.assertNotIn('"</script>"',(out/'index.html').read_text())
                self.assertEqual(app.list_scouts()[0]['fuel'],'q1_balls')
                with self.assertRaises(ValueError):
                    app.plan_fuel("q1")
