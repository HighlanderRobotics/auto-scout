import unittest
from unittest.mock import patch

import numpy as np

from appearance_probe import predictions
from parallax_relabel import corroborate, disputed, distinctive


class AppearanceTests(unittest.TestCase):
    def test_require_absolute_and_relative_similarity(self):
        self.assertFalse(distinctive(None))
        self.assertFalse(distinctive([('a',.93),('b',.91)]))
        self.assertFalse(distinctive([('a',.55),('b',.10)]))
        self.assertTrue(distinctive([('a',.72),('b',.35)]))

    def test_repeat_and_preserve_raw_votes(self):
        votes = {(k,'a'):(None,'b') for k in range(4)}
        strong = {key:'b' for key in votes}
        self.assertEqual(corroborate(votes,strong)[0,'a'],('b','b'))
        self.assertEqual(votes[0,'a'],(None,'b'))
        self.assertEqual(corroborate(votes,dict(list(strong.items())[:3])),votes)
        votes[2,'b'] = ('b',None)
        self.assertEqual(corroborate(votes,strong),votes)

    def test_incompatible_evidence_at_end_of_swap(self):
        selected = {k:(1,0,2) for k in range(4)}
        votes = {(1,'a'):(None,'a'),(2,'b'):(None,'b')}
        self.assertFalse(disputed('abc',selected,range(4),votes))
        votes[3,'b'] = (None,'b')
        self.assertTrue(disputed('abc',selected,range(4),votes))

    @patch('appearance_probe.guard_for')
    @patch('appearance_probe.rank')
    def test_exclude_fold_and_duplicates(self,rank,guard):
        guard.return_value.reason.return_value = None
        guard.return_value.floor.return_value = (20,20)
        def check(v,k,teams,gallery):
            self.assertTrue(gallery['1'])
            self.assertTrue(all(j//25%5!=k//25%5 for j,_ in gallery['1']))
            return None
        rank.side_effect = check
        data = dict(calibration=dict(crop=[0,0]),roster=list('123456'))
        items = [(k,0,[1,1,2,2],'blue',dict(team='1',read='1',p=.99),np.ones(1))
                 for k in (1,5,25,50,50,125)]
        self.assertEqual(list(predictions(data,items)),[('1',None)]*4)
