import unittest

from corner_relabel import repair
from track_candidates import recover, distinct
from terrain import L, W


def observation(x):
    return dict(side='blue',pos=(x,55),box=[x,1,x+30,31],score=.8)


def fixture():
    frames = [dict(t=k/5) for k in range(5)]
    return dict(fps=5,frames=frames,roster=['1','2','3','4','5','6'],
                tracks=[dict(team=t,points=[dict(t=f['t'],x=x*100/L,y=55*100/W)
                        for f in frames]) for t,x in [('1',50),('2',120)]])


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.data = fixture()
        self.rows = [[observation(50),observation(120)] for _ in range(5)]
        self.rows[2].pop()
        self.pool = {2:[observation(120)]}

    def test_current_frame_only(self):
        self.assertEqual(recover(self.data,self.rows,self.pool)[2][0]['guide_team'],'2')
        self.assertFalse(recover(self.data,self.rows,self.pool,1))
        self.assertEqual(len(self.rows[2]),1)

    def test_requires_two_sided_evidence(self):
        self.rows[0].pop()
        self.rows[1].pop()
        self.assertFalse(recover(self.data,self.rows,self.pool))

    def test_no_wrong_color_or_hidden_start(self):
        self.pool[2][0]['side'] = 'red'
        self.assertFalse(recover(self.data,self.rows,self.pool))
        self.pool[2][0]['side'] = 'blue'
        self.data['tracks'][1]['points'][2]['method'] = 'hidden_start'
        self.assertFalse(recover(self.data,self.rows,self.pool))

    def test_duplicate_by_pixel_or_distance(self):
        self.assertFalse(distinct(dict(observation(120),pos=(50,55)),[observation(50)]))
        self.assertFalse(distinct(dict(observation(50),pos=(120,55)),[observation(50)]))

    def test_main_votes_cannot_substitute_for_camera(self):
        for count in (0,1,2):
            data = dict(fps=5,frames=[dict(t=k/5) for k in range(10)],summary={},
                        roster=list('123456'),tracks=[])
            for i,t in enumerate(data['roster']):
                points = [dict(t=k/5,x=100*(50+80*(i^int(i<2 and 2<=k<8)))/L,y=5500/W)
                          for k in range(10)]
                data['tracks'].append(dict(team=t,points=points))
            votes = {(k,'1'):('2',None) for k in range(2+count,8)}
            refs = {(k,'2'):(130,55) for k in range(2,2+count)}
            repair(data,votes,refs)
            self.assertEqual(bool(data['summary']['corner_relabel']),count==2)
