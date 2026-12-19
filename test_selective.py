import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from selective_recovery import classify, read_history, recover, search_windows


class RecoveryTests(unittest.TestCase):
    def test_history_never_uses_future(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            for i in (2,3,10,11):
                np.savez(root/f'qm{i}.npz', **{'4':np.array([i])})
            self.assertEqual(read_history(root,10,['4'])['4'].item(),3)
            self.assertFalse(read_history(root,2,['4']))

    def test_budget_and_empty_track(self):
        data = dict(roster=['4','7'],frames=[dict(robots=[]) for _ in range(12)])
        data['frames'][4]['robots'].append(dict(id='4:1',box=[0,0,100,100],field=[20,20]))
        self.assertEqual(len(search_windows(data,3)),2)
        self.assertEqual(search_windows(data,0),[])

    def test_ambiguous(self):
        v = np.array([[1.,0.]])
        self.assertEqual(classify(v,{'1':v,'2':v},{})[2],0.)

    def test_recovery_guards(self):
        for case in ('good','red','ocr','absent','missing_partner'):
            frames = [dict(t=k/5,robots=[dict(id='u1',box=[1,1,40,40],
                          confidence=.92,field=[45,20])]) for k in range(6)]
            tracks = [dict(team=str(i),points=[]) for i in range(1,7)]
            for i in (1,2):
                if i==2 and case=='missing_partner':
                    continue
                tracks[i]['points'] = [dict(t=k/5,x=50+10*i,y=20,source_id='example') for k in range(6)]
            data = dict(tracks=tracks,frames=frames,summary={},fps=5,roster=list('123456'))
            labels = [('gallery','2',0),('gallery','3',0),('query','u1',0)]
            vec = np.array([[0,1],[0,1],[1,0]],float)
            features = labels,vec,[],{},dict(u1=['red' if case=='red' else 'blue']*3)
            reads = None if case=='absent' else {'u1':{'2':2}} if case=='ocr' else {}
            recover(data,features,{'1':vec[2:]},reads=reads)
            self.assertEqual(len(tracks[0]['points']),6 if case=='good' else 0,case)
            self.assertTrue(all(p['estimated'] for p in tracks[0]['points']))
