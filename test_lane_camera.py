import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

import lane_camera as lane
from coverage_recovery import samples
from terrain import L, W


def point(k, x=118, y=50):
    return dict(t=k/5, x=100*x/L, y=100*y/W)


def match():
    return dict(fps=5, frames=[dict(t=k/5) for k in range(320)],
                roster=list('123456'), summary={},
                tracks=[dict(team='1',points=[point(k) for k in range(50,320)])])


def evidence():
    return {k:[((125,50),(450,267,.5))] for k in range(0,50,2)}


class TestLaneCamera(unittest.TestCase):
    def test_capture_and_resume(self):
        image = np.zeros((1080,1920,3),np.uint8)
        image[982:992,410:495,0] = 255
        image[982:992,1410:1495,2] = 255
        rows = [None]*3
        lane.capture(rows,0,image)
        self.assertTrue(all(rows[0]))
        with patch('lane_camera.cv2.imread',return_value=image) as read:
            lane.extract('frames',3,rows)
            self.assertEqual(read.call_count,1)
        self.assertIsNone(rows[1])
        self.assertEqual(rows[0],rows[2])
        lane.capture(rows,0,image[:720])
        self.assertEqual(rows,[])

    def test_persistent_markings_and_unregistered_views(self):
        rows = [[[(420,270,.8)],[]] if i%2==0 else None for i in range(320)]
        self.assertFalse(any(v and v[0] for v in lane.prune(rows,0)))
        data = match()
        original = deepcopy(data['tracks'])
        reports = lane.recover(data,rows)
        self.assertFalse(any(r['accepted'] for r in reports))
        self.assertEqual(data['tracks'],original)

    def test_cluster_must_be_unique_and_leave(self):
        gap = list(range(50))
        self.assertTrue(lane.candidate(gap,evidence(),[(120,50)]))
        self.assertFalse(lane.candidate(gap,evidence(),[(120,200)]))
        duplicate = {k:v+[((170,50),(550,267,.5))] for k,v in evidence().items()}
        self.assertFalse(lane.candidate(gap,duplicate,[(120,50)]))
        permanent = evidence() | {k+60:v for k,v in evidence().items()}
        self.assertFalse(lane.candidate(gap,permanent,[(120,50)]))

    def test_new_points_are_flagged_and_are_not_reused(self):
        rows = [None]*320
        data = match()
        before = deepcopy(samples(data)['1'])
        def calibrated(data,rows,side):
            return (evidence() if not side else {}),dict(offset=(130,251))
        with patch.object(lane,'calibrated',calibrated):
            lane.recover(data,rows)
            lane.recover(data,rows)
            after = samples(data)['1']
            self.assertEqual(len(after),320)
            self.assertEqual(len(data['tracks'][0]['points']),320)
            self.assertEqual(after[0]['method'],'lane_camera')
            self.assertEqual(after[1]['method'],'lane_motion')
            self.assertTrue(all(after[k]['estimated'] for k in range(50)))
            self.assertTrue(all(after[k]==v for k,v in before.items()))
            duplicate = match()
            duplicate['tracks'].append(dict(team='2',points=[point(k,150) for k in range(50,320)]))
            lane.recover(duplicate,rows)
            self.assertTrue(all(len(pts)==270 for pts in samples(duplicate).values()))

    def test_reject_collision_or_impossible_join(self):
        gap = list(range(50))
        group = {k:v[0] for k,v in evidence().items()}
        self.assertFalse(lane.bridge(gap,group,{50:(125,50)},{15:[(130,55)]}))
        self.assertFalse(lane.bridge(gap,group,{50:(370,50)},{}))


class TestHistory(unittest.TestCase):
    def test_prior_event_scope_and_time_order(self):
        from tempfile import TemporaryDirectory
        from lane_history import previous
        with TemporaryDirectory() as root:
            for match in ('2026cagle_qm2','2026cagle_qm11','2026other_qm3','2026cagle_qm9'):
                previous(root,match,0)[0].touch()
            _,files=previous(root,'2026cagle_qm9',0)
            self.assertEqual([p.name for p in files],['2.npz'])
            self.assertFalse(previous(root,'2026cagle_qm9',1)[1])
            self.assertIsNone(previous(root,'../qm5',1)[0])

    def test_consensus_requires_two_consistent_projections(self):
        from lane_history import consensus
        self.assertIsNone(consensus([(125,265)]))
        self.assertIsNone(consensus([(125,265),(125,310)]))
        self.assertEqual(consensus([(125,265),(135,267),(330,302)]),(130,266))

    def test_coordinate_transfer(self):
        from lane_history import align
        rng=np.random.default_rng(123)
        xy=rng.uniform([10,60],[750,270],size=(120,2)).astype('float32')
        descriptor=rng.random((120,128)).astype('float32')
        before = xy,descriptor
        after = (xy+[50,-4]).astype('float32'),descriptor
        np.testing.assert_allclose(align(after,before,(100,255)),[150,251],atol=.001)
        scaled = (xy*1.7).astype('float32'),descriptor
        self.assertIsNone(align(scaled,before,(100,255)))

    def test_decoder_callback_preserves_detector_crop(self):
        from unittest.mock import MagicMock
        import tempfile
        from pathlib import Path
        from dense_detector import cache
        image = np.zeros((1080,1920,3),np.uint8)
        model = MagicMock()
        prediction = MagicMock()
        prediction.boxes.data.cpu.return_value.tolist.return_value = [[5,10,35,40,.91,1]]
        model.predict.return_value = [prediction]
        rows = [None]
        with tempfile.TemporaryDirectory() as folder, patch('dense_detector.cv2.imread',return_value=image):
            cache(model,Path(folder),Path(folder)/'dense',[0,233,1920,720],[0],'cpu',
                  on_frame=lambda k,im: lane.capture(rows,k,im))
        self.assertEqual(model.predict.call_args.args[0][0].shape,(487,1920,3))
        self.assertEqual(rows,[[[],[]]])
