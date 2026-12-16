import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import field_fuel as field
import fuel_links as links
from fuel_tracks import flight


class FieldFuelTests(unittest.TestCase):
    def test_touching_and_separate(self):
        crop=np.zeros((400,700,3),np.uint8)
        for x in [70,86,260,496]:
            cv2.circle(crop,(x,350),9,(0,235,255),-1)
        pts=field.detect(crop)
        self.assertEqual(len(pts),4)
        for p,x in zip(pts,[70,86,260,496]):
            self.assertLessEqual(abs(p[0]-x),2)

    def test_roll_stop_gap_and_off_field(self):
        stream=[[(80+3*t,540,165),(350,620,130),(510,580,150)] for t in range(45)]
        del stream[16][0]
        mask=np.zeros((1080,1920),np.uint8)
        mask[500:800,:420]=1
        tracks=list(field.field_tracks(stream,mask,[[0,0]]*45,460))
        self.assertEqual(sorted(map(len,tracks)),[44,45])
        self.assertEqual(field.compress(tracks[1],[[0,0]]*45),[[0,44,350,620]])
        self.assertNotIn(16,[p[0] for p in tracks[0]])

    def test_arc_with_camera_offset(self):
        stream=[[(300+10*i,round(225+.5*(i-12)**2)+30,120)] for i in range(27)]
        cal=dict(image_size=[1920,1080],translations=[[0,0,30]])
        data=field.analyze(stream,cal,np.diag([.06,.1,1]),dict(blue=(545,310,55)),405,30,5,1,flight)
        self.assertEqual(len(data['flights']),1)
        self.assertEqual(data['flights'][0]['side'],'blue')
        self.assertEqual(data['flights'][0]['points'][0][2],327)

    def test_unique_only_rejoin(self):
        def make(x):
            return dict(tracks=[dict(id=1,spans=[[0,3,250,500]]),dict(id=2,spans=[[9,20,x,500]])],
                        flights=[],shifts=[[0,0]]*21,hubs={'blue':[200,300,80]})
        data=make(251)
        field.reconnect(data)
        self.assertEqual(data['rejoined'],1)
        self.assertEqual(len(data['tracks'][0]['spans']),2)
        data=make(251)
        data['tracks'].append(dict(id=3,spans=[[9,20,248,500]]))
        field.reconnect(data)
        self.assertEqual(data['rejoined'],0)

    def test_source_and_ambiguity(self):
        f=dict(points=[[i+10,310+i*5,360-18*i+i*i*.5] for i in range(18)],
               start=10,side='blue',fit_error_px=1.)
        boxes={6:[('123',[250,420,350,500])]}
        roster={'123':'blue','456':'blue'}
        self.assertEqual(links.launch(f,boxes,roster,[[0,0]]*40)['team'],'123')
        boxes[6].append(('456',[248,419,348,500]))
        self.assertIsNone(links.launch(f,boxes,roster,[[0,0]]*40))
        boxes[6].pop()
        f['side']='red'
        self.assertIsNone(links.launch(f,boxes,roster,[[0,0]]*40))

    def test_no_double_credit_across_ocr_corrections(self):
        flights=[dict(approach=t,side="blue",launch=dict(team='123')) for t in [15,20,26,60,90,300]]
        obs=[dict(time=t,blue=n) for t,n in [(2,2),(3,4),(4,3),(5,4),(6,9),(12,30)]]
        out=links.reconcile(flights,obs,30,14)['blue']
        self.assertEqual(out['teams']['123'],2)
        self.assertEqual(out['unresolved'],5)
        self.assertEqual(out['covered_fuel'],7)
        self.assertNotIn('ocr_weight',flights[-1])

    def test_wrong_video_not_attached(self):
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)/'matches'/'qm1'
            folder.mkdir(parents=True)
            (folder/'match.json').write_text(json.dumps(dict(source="https://youtu.be/test",auto_start=0)))
            (folder/'calibration.json').write_text(json.dumps(dict(image_size=[1920,1080])))
            (folder/'lovat.json').write_text(json.dumps(dict(videoKey='other')))
            data=dict(fps=30,flights=[])
            links.enrich(data,folder)
            self.assertIsNone(data['ocr_source'])
