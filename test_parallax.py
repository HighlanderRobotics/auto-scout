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


class SupportTests(unittest.TestCase):
    @staticmethod
    def box(x,score=.8):
        return dict(pos=(x,100),side='blue',score=score,box=[x,2,x+40,38],confirmed=False)

    def test_anchors_cannot_invent_a_detection(self):
        from supported_detections import supported
        rows = [[self.box(50)],[],[self.box(70)]]
        self.assertFalse(supported(rows,[[],[],[]])[1])
        self.assertFalse(supported(rows,[[],[self.box(140,.1)],[]])[1])
        candidate = self.box(60,.1)
        found = supported(rows,[[],[candidate],[]])
        self.assertTrue(found[1][0]['temporal_support'])
        self.assertEqual(found[1][0]['box'],candidate['box'])
        self.assertFalse(rows[1])

    def test_one_sided_and_duplicated_candidates(self):
        from supported_detections import supported
        rows = [[self.box(50)],[],[]]
        self.assertFalse(supported(rows,[[],[self.box(60,.1)],[]])[1])
        rows[2] = [self.box(70)]
        self.assertEqual(len(supported(rows,[[],[self.box(60,.1),self.box(63,.1)],[]])[1]),1)

    def test_collapsed_calibration_is_rejected(self):
        from parallax_fusion import fit
        import numpy as np
        xy = np.array([[k,220+70*(k%6),270+12*(k//6),130.,152.] for k in range(36)])
        self.assertIsNone(fit(xy))
        xy[:,3] = (xy[:,1]-150)*.3
        xy[:,4] = (xy[:,2]-250)*2
        self.assertIsNotNone(fit(xy))

    def test_appearance_has_an_exclusion_window(self):
        from parallax_audit import rank
        import numpy as np
        v = np.array([1.,0.])
        other = np.array([0.,1.])
        bank = {'a':[(0,v),(5,v)],'b':[(15,other),(20,other)]}
        self.assertIsNone(rank(v,30,['a','b'],bank))
        self.assertEqual(rank(v,50,['a','b'],bank)[0][0],'a')


class RelabelTests(unittest.TestCase):
    @staticmethod
    def fixture():
        roster = list("123456")
        tracks = []
        for i,team in enumerate(roster):
            points = []
            for k in range(20):
                slot = 1-i if i<2 and 5<=k<15 else i
                points.append(dict(t=k/5,x=10+slot*12,y=30))
            tracks.append(dict(team=team,points=points))
        return dict(fps=5,roster=roster,summary={},tracks=tracks,
                    frames=[dict(t=k/5) for k in range(20)])

    def test_repeated_crossing_and_original_preserved(self):
        from parallax_relabel import relabel
        from coverage_recovery import samples
        d = self.fixture()
        before = samples(d)
        relabel(d,{(k,'1'):('2',None) for k in (6,9,13)})
        after = samples(d)
        self.assertEqual(after['2'][9]['x'],before['1'][9]['x'])
        self.assertEqual(after['2'][9]['original_team'],'1')
        self.assertTrue(after['2'][9]['estimated'])
        self.assertEqual(d['tracks'][1]['original_points'][9],before['2'][9])
        self.assertEqual(after['2'][16],before['2'][16])
        for k in range(20):
            self.assertEqual(sorted(p[k]['x'] for p in before.values()),
                             sorted(p[k]['x'] for p in after.values()))

    def test_appearance_alone_cannot_relabel(self):
        from parallax_relabel import relabel
        d = self.fixture()
        votes = {(k,'1'):(None,'2') for k in range(5,15)}
        votes[7,'1'] = ('2','2')
        relabel(d,votes)
        self.assertFalse(d['summary']['parallax_relabel'])

    def test_reject_new_jumps(self):
        from parallax_relabel import relabel
        d = self.fixture()
        for i,track in enumerate(d['tracks']):
            for p in track['points']:
                p['x'] = 10+i*12
        votes = {(k,'1'):('2' if 5<=k<15 else '1',None) for k in range(20)}
        relabel(d,votes)
        self.assertFalse(d['summary']['parallax_relabel'])


class MergeTests(unittest.TestCase):
    def test_only_close_supported_gaps(self):
        from copy import deepcopy
        from merge_replays import merge
        from coverage_recovery import samples
        data = RelabelTests.fixture()
        data['summary']['coverage_pass'] = {'direct_candidates':0}
        alt = deepcopy(data)
        data['tracks'][0]['points'].pop(9)
        alt['tracks'][0]['points'][9]['estimated'] = True
        baseline = samples(data)
        far = deepcopy(alt)
        far['tracks'][0]['points'][9]['x'] += 60
        self.assertFalse(merge(data,far))
        self.assertEqual(merge(data,alt),{'1':1})
        for t,pts in baseline.items():
            for k,p in pts.items():
                self.assertEqual(samples(data)[t][k],p)
        self.assertFalse(merge(data,alt))

    def test_missing_slot_cannot_agree(self):
        from parallax_relabel import check
        data = RelabelTests.fixture()
        data['tracks'][0]['points'].pop(5)
        self.assertEqual(check(data,{(5,'1'):('1',None)})['new_conflicts'],1)
