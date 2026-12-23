import unittest
from lane_sightings import recover


class LaneSightings(unittest.TestCase):
    def setUp(self):
        self.data = dict(roster=list('123456'),fps=5,frames=[dict(t=k/5) for k in range(3)],
            tracks=[dict(team='4',points=[dict(t=k/5,x=80,y=10,
                method='lane_motion' if k==1 else 'lane_camera',
                stripe_uv_score=[360,285,.7]) for k in range(3)])])
        self.data["tracks"].extend(dict(team=t,points=[]) for t in "12356")
        self.rows = [[],[],[]]
        self.cache = {k:[[],[[550,220,650,300,.91,1],[560,278,640,292,.85,4]]] for k in range(3)}

    def run_case(self):
        return recover(self.data,self.rows,self.cache)

    def test_actual_box_required_even_between_stripes(self):
        self.assertEqual(self.run_case()[1][0]['box'],[1510,940,1610,1020])
        self.assertEqual(self.rows,[[],[],[]])
        self.cache[1][1].pop()
        self.assertEqual(self.run_case(),self.rows)

    def test_alliance_and_location(self):
        self.cache[0][1][1][-1] = 3
        self.cache[2][1][1][1:4] = [249,640,262]
        self.assertEqual(self.run_case(),self.rows)

    def test_no_duplicate_view_or_field_location(self):
        self.rows[0].append(dict(box=[1510,940,1610,1020],pos=[30,30],side='red'))
        self.rows[1].append(dict(box=[200,300,320,400],pos=[522,32],side='red'))
        self.assertEqual(list(map(len,self.run_case())),[1,1,1])

    def test_misaligned(self):
        del self.cache[0]
        with self.assertRaises(ValueError):
            self.run_case()
