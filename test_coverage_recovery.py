import unittest
from copy import deepcopy

from coverage_recovery import feasible, recover, samples, track_votes
from terrain import L, W, valid, inches


def point(k,x=300,y=100):
    return dict(t=k/5,x=x*100/L,y=y*100/W,source_id='1:7')


def box(x=300,y=100,side='blue',read=None):
    return dict(pos=(x,y),side=side,score=.85,box=[10,20,50,60],origin='local',
                confirmed=True,read=read)


def fixture():
    return dict(fps=5,summary={},roster=list('123456'),
                frames=[dict(t=k/5) for k in range(130)],
                tracks=[dict(team='1',points=[point(k) for k in range(10,120)])])


class Recovery(unittest.TestCase):
    def test_edges_need_boxes(self):
        data = fixture()
        original = deepcopy(data)
        recover(data,[[] for _ in data['frames']])
        self.assertEqual(data['tracks'],original['tracks'])
        recover(data,[[box()] for _ in data['frames']])
        v = samples(data)['1']
        self.assertEqual(len(v),130)
        self.assertEqual(v[125]['method'],'detector_track')
        self.assertTrue(v[0]['estimated'])
        for p in original['tracks'][0]['points']:
            self.assertEqual(v[round(p['t']*5)],p)

    def test_reject_ambiguous_and_incompatible(self):
        for candidates in ([box(295),box(305)],[box(590)],[box(side='red')],[box(read='2')]):
            data = fixture()
            recover(data,[candidates]*130)
            self.assertEqual(len(samples(data)['1']),110)

    def test_single_box_cannot_support_two_teams(self):
        data = fixture()
        data['tracks'].append(dict(team='2',points=[point(k,350) for k in range(10,120)]))
        recover(data,[[box(325)]]*130)
        self.assertFalse(any(0 in v for v in samples(data).values()))

    def test_missing_team_stays_empty(self):
        data = fixture()
        data['tracks'].append(dict(team='2',points=[]))
        data['tracks'].append(dict(team='3',points=[point(k,390) for k in range(130)]))
        recover(data,[[box(450)]]*130)
        self.assertEqual(samples(data)['2'],{})

    def test_projection_and_evidence(self):
        for p in ((0,150),(175,167),(655,200),(320,318)):
            self.assertTrue(valid(feasible(p)))
        tracks = [dict(robots=[dict(track=45)]) for _ in range(3)]
        ev = [dict(kind='ocr',confidence=1.,text='1',ri=0,fi=i) for i in range(2)]
        self.assertEqual(track_votes(tracks,ev[:1],['1']),{})
        self.assertEqual(track_votes(tracks,ev,['1']),{45:'1'})
        self.assertEqual(track_votes(tracks,ev+[dict(ev[0],fi=2,text='2')],['1','2']),{})


class EdgeTests(unittest.TestCase):
    def test_stopped_horizon_and_no_recursion(self):
        from edge_motion import edges
        data = fixture()
        edges(data)
        pts = samples(data)['1']
        self.assertEqual((min(pts),max(pts)),(5,124))
        self.assertEqual(pts[5]['method'],'edge_still')
        self.assertEqual(pts[5]['anchor_t'],2.)
        self.assertEqual(pts,samples(edges(data))['1'])

    def test_fast_and_stationary(self):
        from edge_motion import predict
        self.assertEqual(len(predict([(300,70),(285,70),(270,70)],5)),2)
        self.assertEqual(predict([(300,70),(250,70),(200,70)],5),[])
        self.assertFalse(predict([(20,80),(40,80),(60,80)],5))


class AdditionalEvidence(unittest.TestCase):
    def test_bounded_stationary_gap(self):
        for end,shift,allowed in [(70,0,True),(71,0,False),(70,20,False)]:
            data=fixture()
            data['tracks'][0]['points']=[point(k,300+(shift if k>=end else 0))
                for k in range(130) if k<=20 or k>=end]
            recover(data,[[] for _ in data['frames']])
            positions=samples(data)['1']
            self.assertEqual(40 in positions,allowed)
            if allowed:
                self.assertEqual(positions[40]['method'],'stationary_gap')

    def test_conflicting_names_need_both_signals(self):
        from missing_identity import resolve
        import numpy as np
        data=fixture()
        data['tracks'].extend([dict(team=t,points=[]) for t in '23'])
        for k,f in enumerate(data['frames']):
            f['robots']=[dict(id='u'+str(10+k%3),field=[80,40],confidence=.9,box=[1,2,3,4])]
        current={'1':np.tile([1.,0],(8,1)),'2':np.tile([0.,1],(8,1))}
        previous={'3':current['1']}
        votes={10:'1',11:'1',12:'1'}
        self.assertFalse(resolve(data,{10:'1'},current,previous))
        self.assertFalse(resolve(data,votes,current,{}))
        self.assertFalse(resolve(data,votes|{7:'1'},current,previous))
        change=resolve(data,votes,current,previous)
        self.assertEqual(change[0]['reassigned'],110)
        self.assertEqual(len(data['tracks'][0]['original_points']),110)
        self.assertTrue(all(p['estimated'] for p in samples(data)['3'].values()))

    def test_lower_view_abstains_without_pairs(self):
        from lower_views import register
        self.assertIsNone(register(fixture(),{},0)[0])

    def test_direct_requires_support_and_deduplicates(self):
        from coverage_recovery import direct
        self.assertEqual(direct([[]],0),[])
        self.assertEqual(len(direct([[box(),box(310)]],0)),1)
        weak=dict(box(),confirmed=False,score=.2)
        self.assertFalse(direct([[weak]],0))
        self.assertEqual(len(direct([[box()],[weak],[box()]],1)),1)

    def test_stationary_clutter_requires_independent_support(self):
        from coverage_recovery import suppress_clutter
        weak=dict(box(),confirmed=False,score=.48)
        frames=[[weak] for _ in range(15)]
        self.assertFalse(any(suppress_clutter(frames,5)))
        for support in (dict(read='1'),dict(confirmed=True),dict(score=.91)):
            frames[7]=[dict(weak,**support)]
            self.assertTrue(all(suppress_clutter(frames,5)))
        self.assertEqual(len(frames[0]),1)


class DetectorCache(unittest.TestCase):
    def test_resume_only_matching_chunks_and_retry_empty(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import MagicMock, patch
        import numpy as np
        from dense_detector import cache

        def result(boxes):
            prediction = MagicMock()
            prediction.boxes.data.cpu.return_value.tolist.return_value = boxes
            return prediction

        robot = [[0, 0, 50, 50, .92, 0]]
        model = MagicMock()
        model.predict.side_effect = [[result(robot), result([])], [result(robot)]]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = (model, root, root/'cache', [0, 0, 60, 60])
            with patch('dense_detector.cv2.imread',return_value=np.zeros((60,60,3))):
                cache(*args,[0,2],'cpu')
                cache(*args,[0,2],'cpu')
                with self.assertRaises(ValueError):
                    cache(*args,[0,1],'cpu')
            self.assertEqual(model.predict.call_count,2)
            self.assertEqual(json.loads((root/'cache/0000.json').read_text()),
                             {'0':robot,'2':robot})
