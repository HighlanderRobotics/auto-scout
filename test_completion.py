import unittest
from copy import deepcopy

import numpy as np

from path_completion import complete, smooth
from terrain import L, W, upgrade


def point(t, x):
    return dict(t=t, x=x*100/L, y=80*100/W, source_id='1:2')


def sample():
    frames = [dict(t=i/5, robots=[]) for i in range(31)]
    for f in frames[12:19]:
        f['robots'].append(dict(id='u5', confidence=.9, field=[300*100/L,80*100/W]))
    return dict(identity_mode='team', fps=5, summary={}, frames=frames,
                tracks=[dict(points=[point(0,300),point(6,300)])])


class CompletionTests(unittest.TestCase):
    def test_constant_velocity(self):
        truth = np.arange(50.).reshape(-1,2)
        sparse = truth.copy()
        sparse[3:21] = np.nan
        np.testing.assert_allclose(smooth(sparse,5),truth,atol=1e-8)

    def test_long_gap(self):
        data = sample()
        before = deepcopy(data)
        upgrade(data)
        self.assertEqual(data['frames'],before['frames'])
        pts = data['tracks'][0]['points']
        self.assertEqual(len(pts),31)
        self.assertEqual(data['summary']['anonymous_estimates'],7)
        self.assertTrue(all(p['estimated'] for p in pts[1:-1]))
        self.assertEqual([pts[0],pts[-1]],before['tracks'][0]['points'])
        self.assertEqual(deepcopy(data),upgrade(data))

    def test_ambiguity_and_missing_support(self):
        for case in ('conflict','duplicate','occupied','single','weak','unbounded'):
            data = sample()
            frames = data['frames']
            tracks = [data['tracks'][0]['points']]
            if case=='conflict':
                tracks.append([point(0,310),point(6,310)])
            if case=='occupied':
                tracks.append([point(f['t'],310) for f in frames])
            if case=='unbounded':
                tracks[0].pop()
            for f in frames[12:19]:
                if case=='duplicate':
                    f['robots'].append(dict(f['robots'][0],id='u6'))
                if case=='weak':
                    f['robots'][0]['confidence']=.2
                if case=='single' and f['t']!=3:
                    f['robots'].clear()
            self.assertEqual(complete(tracks,frames,5),tracks,case)
