import unittest
import numpy as np

from gap_bridge import best_chain, PARAMS, select_bridges
from identity_solver import Problem, PARAMS as SOLVER
from test_identity_solver import CFG, build
from terrain import reliable_anchors, L, W


class Floor:
    def floor(self, frame, box):
        return box[0], box[1]


def box(x):
    return [x, 10, x+20, 30]


class Recovery(unittest.TestCase):
    def test_skip_bystander_and_check_reentry(self):
        c = {"box":box(135), "confidence":.98}
        good = {"box":box(11), "confidence":.25}
        for pool in [[good,c],[c,good]]:
            chain,_ = best_chain((0,box(0)),(2,box(20)),[1],{1:pool},5,PARAMS,Floor())
            self.assertIs(chain[0][3],good)
        self.assertIsNone(best_chain((0,box(0)),(2,box(160)),[1],{1:[good]},5,PARAMS,Floor()))
        self.assertEqual(best_chain((0,box(0)),(2,box(20)),[1],{1:[c]},5,PARAMS,Floor())[0],[])

    def test_contest(self):
        c = dict(box=box(2))
        a = dict(team='1',score=.8,boxes=[(1,c)])
        b = dict(team='2',score=.75,boxes=[(1,c)])
        self.assertEqual(select_bridges([b,a],True),[])
        b['score'] = .3
        self.assertEqual(select_bridges([b,a],True),[a])

    def test_archive_only_removes_unsupported_recoveries(self):
        def point(i,x,recovered):
            return dict(t=i/5,x=x*100/L,y=90*100/W,source_id="1:None" if recovered else "1:5")
        pts = [point(0,60,False),point(1,65,True),point(2,300,True),point(3,70,False)]
        clean,removed = reliable_anchors(pts)
        self.assertEqual(removed,1)
        self.assertEqual([p["t"] for p in clean],[0,.2,.6])
        self.assertTrue(clean[1]["bridged"])
        self.assertNotIn("bridged",pts[1])

    def test_motion_split_and_empty_assignment(self):
        tracks,features,evidence = build(1,lambda t:[(1,"1",45)])
        problem = Problem(CFG,tracks,features,evidence,None,SOLVER)
        problem.positions = [(80,100),(90,100),(100,100),(102,55),(111,52)]
        scores = np.zeros((5,6))
        pieces = problem.pieces(scores)
        self.assertEqual([p["dets"] for p in pieces],[[0,1,2],[3,4]])
        self.assertFalse(problem.conflicts(pieces))
        problem.positions[3] = (250,50)
        self.assertEqual(problem.conflicts(pieces),[(0,1)])
        self.assertEqual(problem.assign(pieces,scores,[])[0],[None,None])

    def test_gallery_never_uses_hidden_reads(self):
        tracks,features,evidence = build(4,lambda t:[(1,"1",45)])
        for i in range(20):
            evidence.append(dict(kind="ocr",fi=i,ri=0,text="1",confidence=.99))
        p = Problem(CFG,tracks,features,evidence,None,dict(SOLVER,hide_reads=[0,4]))
        self.assertFalse(p.gallery_votes().any())
        p = Problem(CFG,tracks,features,evidence,None,SOLVER)
        self.assertGreater(p.gallery_votes()[0,0],0)
