import unittest

from narrow_camera import bridge,supported,search


def hit(x=90,number='8033',read='8033',confidence=.99):
    return ((x,35),[400,930,438,1000],
            dict(team=number,read=read,p=confidence),.9)


class NarrowCameraTest(unittest.TestCase):
    def test_distinct_frames_and_exact_number(self):
        self.assertFalse(supported({1:hit()},'8033'))
        self.assertFalse(supported({1:hit(read='8035'),2:hit(read='8035')},'8033'))
        self.assertFalse(supported({1:hit(),2:hit(read='8035',confidence=.92)},'8033'))
        self.assertTrue(supported({1:hit(),2:hit(read='8035')},'8033'))
        self.assertFalse(supported({1:hit(),2:hit(),3:hit(90,'597','597')},'8033'))

    def test_handoff_and_clutter(self):
        hits = {k:hit() for k in range(4,12)}
        hits[11] = hit(103)
        occupied = {k:[] for k in range(1,12)}
        path = bridge(0,12,(185,35),(168,35),hits,occupied)
        self.assertEqual(len(path),11)
        self.assertLessEqual(168-path[11][0],36)
        occupied[7] = [(90,35)]
        self.assertFalse(bridge(0,12,(185,35),(168,35),hits,occupied))

    def test_cannot_extend_unreachable_path(self):
        hits = {k:hit() for k in range(4,12)}
        occupied = {k:[] for k in range(1,12)}
        self.assertFalse(bridge(0,12,(185,35),(220,35),hits,occupied))
        hits[7] = hit(180)
        self.assertFalse(bridge(0,12,(185,35),(90,35),hits,occupied))

    def test_reject_break_in_camera_track(self):
        hits = {k:hit() for k in range(1,12)}
        p,_,r,s = hits[7]
        hits[7] = p,[700,920,750,995],r,s
        self.assertFalse(bridge(0,12,(90,35),(90,35),hits,{k:[] for k in hits}))

    def test_hidden_coordinates_are_excluded_and_ambiguity_abstains(self):
        from terrain import L,W
        data = dict(roster=['1','8033','3','4','5','6'],frames=[dict(t=k/5) for k in range(13)],
                    tracks=[dict(team=t,points=[]) for t in ['1','8033','3','4','5','6']])
        data['tracks'][1]['points'] = [dict(t=k/5,x=(90 if k in (0,12) else 300)*100/L,
                                            y=35*100/W) for k in range(13)]
        pool = {(k,0):[hit()] for k in range(1,12)}
        self.assertFalse(list(search(data,pool)))
        match, = list(search(data,pool,mask=11))
        self.assertAlmostEqual(match[-1][6][0],90)
        pool[6,0].append(hit(145))
        self.assertFalse(list(search(data,pool,mask=11)))
